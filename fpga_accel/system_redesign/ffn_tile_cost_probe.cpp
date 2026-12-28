#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "gguf.h"
#include "json.hpp"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::ordered_json;
using Clock = std::chrono::steady_clock;
static void require(bool ok, const char * why) { if (!ok) throw std::runtime_error(why); }
static void sync_gpu() { require(cudaDeviceSynchronize() == cudaSuccess, "CUDA synchronization"); }
static double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b-a).count();
}
static void save(const std::string & path, const json & value) {
    std::ofstream f(path); f << value.dump(2) << '\n'; require(bool(f), "JSON write");
}
static long freq() {
    long value = -1; std::ifstream f("/sys/class/devfreq/17000000.gv11b/cur_freq"); f >> value; return value;
}

struct Launch { uintptr_t function; dim3 grid, block; size_t shared; int status; };
static bool tracing = false;
static std::vector<Launch> launches;
static int route_calls = 0;
extern "C" cudaError_t __real_cudaLaunchKernel(const void *, dim3, dim3, void **, size_t, cudaStream_t);
extern "C" cudaError_t __wrap_cudaLaunchKernel(const void * f, dim3 grid, dim3 block,
        void ** args, size_t shared, cudaStream_t stream) {
    const auto status = __real_cudaLaunchKernel(f, grid, block, args, shared, stream);
    if (tracing) launches.push_back({reinterpret_cast<uintptr_t>(f), grid, block, shared, int(status)});
    return status;
}
extern "C" bool real_mmq(ggml_type, int, int64_t, int64_t)
    asm("__real__Z24ggml_cuda_should_use_mmq9ggml_typeill");
extern "C" bool wrapped_mmq(ggml_type, int, int64_t, int64_t)
    asm("__wrap__Z24ggml_cuda_should_use_mmq9ggml_typeill");
extern "C" bool wrapped_mmq(ggml_type type, int cc, int64_t rows, int64_t experts) {
    if (type == GGML_TYPE_Q8_0 && cc == 720 && rows >= 40 && rows <= 72 && experts == 0) {
        ++route_calls; return true;
    }
    return real_mmq(type, cc, rows, experts);
}

struct Graph {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_tensor * input = nullptr, * ids32 = nullptr, * ids64 = nullptr, * dest = nullptr, * output = nullptr;
    std::vector<int32_t> select;
    std::vector<int64_t> scatter;
    std::vector<float> baseline, first;
    std::string arm, path;
    int text = 0, visual = 0;
    ~Graph() { if (buffer) ggml_backend_buffer_free(buffer); if (ctx) ggml_free(ctx); }
};

static std::unique_ptr<Graph> build(ggml_backend_t backend, const std::array<ggml_tensor *,3> & w,
        int text, int visual, const std::string & arm, bool routed, const std::vector<float> & full) {
    auto g = std::make_unique<Graph>();
    g->text = text; g->visual = visual; g->arm = arm; g->path = routed ? "gather_ffn_scatter" : "ffn_only";
    const int rows = text + visual, total = text + 32;
    for (int i=0; i<text; ++i) g->select.push_back(i);
    for (int i=0; i<visual; ++i) {
        const int position = i < 4 ? i*8 : (i-4) + (i-4)/7 + 1;
        // After the four fixed anchors, enumerate the remaining positions in order.
        g->select.push_back(text + position);
    }
    auto sorted = g->select; std::sort(sorted.begin(), sorted.end());
    require(std::adjacent_find(sorted.begin(),sorted.end()) == sorted.end() && sorted.back() < total,
            "unique bounded selection");
    g->scatter.assign(g->select.begin(), g->select.end());
    g->ctx = ggml_init({4<<20, nullptr, true}); require(g->ctx, "graph context");
    g->input = ggml_new_tensor_2d(g->ctx, GGML_TYPE_F32, 2560, routed ? total : rows);
    ggml_set_input(g->input);
    auto * x = g->input;
    if (routed) {
        g->ids32 = ggml_new_tensor_1d(g->ctx, GGML_TYPE_I32, rows);
        g->ids64 = ggml_new_tensor_1d(g->ctx, GGML_TYPE_I64, rows);
        ggml_set_input(g->ids32); ggml_set_input(g->ids64);
        x = ggml_get_rows(g->ctx, x, g->ids32);
    }
    auto * gate = ggml_mul_mat(g->ctx, w[0], x);
    auto * up = ggml_mul_mat(g->ctx, w[1], x);
    auto * hidden = ggml_mul(g->ctx, ggml_silu(g->ctx, gate), up);
    auto * y = ggml_mul_mat(g->ctx, w[2], hidden);
    if (routed) {
        g->dest = ggml_new_tensor_2d(g->ctx, GGML_TYPE_F32, 2560, total);
        ggml_set_input(g->dest);
        y = ggml_set_rows(g->ctx, g->dest, y, g->ids64);
    }
    g->output = y; ggml_set_output(y);
    g->graph = ggml_new_graph_custom(g->ctx, 64, false);
    ggml_build_forward_expand(g->graph, y);
    for (int i=0; i<ggml_graph_n_nodes(g->graph); ++i)
        require(ggml_backend_supports_op(backend,ggml_graph_node(g->graph,i)), "unsupported GPU op");
    g->buffer = ggml_backend_alloc_ctx_tensors(g->ctx, backend); require(g->buffer,"graph allocation");
    std::vector<float> packed(rows*2560);
    for (int i=0; i<rows; ++i) std::copy_n(full.data()+g->select[i]*2560,2560,packed.data()+i*2560);
    const auto & values = routed ? full : packed;
    ggml_backend_tensor_set(g->input, values.data(), 0, values.size()*sizeof(float));
    if (routed) {
        g->baseline.resize(total*2560);
        for (size_t i=0;i<g->baseline.size();++i) g->baseline[i]=float(int(i%53)-26)*0.001f;
        ggml_backend_tensor_set(g->dest,g->baseline.data(),0,g->baseline.size()*sizeof(float));
        ggml_backend_tensor_set(g->ids32,g->select.data(),0,g->select.size()*sizeof(int32_t));
        ggml_backend_tensor_set(g->ids64,g->scatter.data(),0,g->scatter.size()*sizeof(int64_t));
    }
    return g;
}

int main(int argc, char ** argv) {
    if (argc != 3) return 2;
    const std::string model = argv[1], dir = argv[2];
    int started=0, completed=0;
    auto counters = [&] { save(dir+"/COUNTERS.json",{{"operator_graphs_started",started},
        {"operator_graphs_completed",completed},{"full_model_calls",0},{"training_updates",0},{"FPGA_operations",0}}); };
    try {
        counters(); cudaDeviceProp device{};
        require(cudaGetDeviceProperties(&device,0)==cudaSuccess && device.major==7 && device.minor==2,"NX sm72 required");
        save(dir+"/DEVICE.json",{{"name",device.name},{"cc",720},{"shared_memory_per_block",device.sharedMemPerBlock},
            {"shared_memory_optin",device.sharedMemPerBlockOptin},{"global_memory",device.totalGlobalMem}});
        auto * meta=gguf_init_from_file(model.c_str(),{true,nullptr}); require(meta,"GGUF header");
        auto * ctx=ggml_init({2<<20,nullptr,true}); require(ctx,"weight metadata context");
        std::array<ggml_tensor *,3> weights{};
        std::array<std::string,3> names{{"blk.15.ffn_gate.weight","blk.15.ffn_up.weight","blk.15.ffn_down.weight"}};
        json tensors=json::array(); size_t bytes=0;
        for (int i=0;i<3;++i) {
            const int id=gguf_find_tensor(meta,names[i].c_str()); require(id>=0,"missing weight");
            const auto * shape=gguf_get_tensor_ne(meta,id);
            require(gguf_get_tensor_type(meta,id)==GGML_TYPE_Q8_0 && shape[0]==(i==2?9728:2560) &&
                shape[1]==(i==2?2560:9728) && shape[2]==1 && shape[3]==1,"fixed Q8 MLP shape");
            weights[i]=ggml_new_tensor_2d(ctx,GGML_TYPE_Q8_0,shape[0],shape[1]);
            ggml_set_name(weights[i],names[i].c_str()); bytes+=ggml_nbytes(weights[i]);
            tensors.push_back({{"name",names[i]},{"bytes",ggml_nbytes(weights[i])},
                {"offset",gguf_get_data_offset(meta)+gguf_get_tensor_offset(meta,id)}});
        }
        auto backend=ggml_backend_cuda_init(0); require(backend,"CUDA backend");
        auto buffer=ggml_backend_alloc_ctx_tensors(ctx,backend); require(buffer,"weight allocation");
        ggml_backend_buffer_set_usage(buffer,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        std::ifstream file(model,std::ios::binary); require(bool(file),"read-only model open");
        for (int i=0;i<3;++i) {
            std::vector<char> payload(ggml_nbytes(weights[i]));
            file.seekg(tensors[i].at("offset").get<size_t>()); file.read(payload.data(),payload.size());
            require(bool(file),"selected weight read"); ggml_backend_tensor_set(weights[i],payload.data(),0,payload.size());
        }
        file.close(); gguf_free(meta); sync_gpu();
        save(dir+"/METADATA.json",{{"tensors",tensors},{"selected_weight_bytes",bytes},
            {"weight_buffer_bytes",ggml_backend_buffer_get_size(buffer)},
            {"input","deterministic synthetic F32; no task images or answers"},
            {"timing_boundary","GPU-resident FFN including Q8 activation quantization; routed path adds gather/scatter and separately timed index upload; excludes score generation and affine bypass"},
            {"warmups",2},{"formal_repeats",9},{"trace_repeats",1},{"graph_cap",360}});
        std::ofstream csv(dir+"/runs.csv");
        csv<<"text_rows,visual_rows,real_rows,arm,path,repeat,warmup,index_upload_ms,compute_ms,service_ms,freq_before,freq_after,repeat_max_abs\n"<<std::setprecision(17);
        for (int text=36;text<=40;++text) {
            const int refill=text==36?4:48-text;
            std::vector<float> full((text+32)*2560);
            for(size_t i=0;i<full.size();++i) full[i]=float(int((i*17+(i/2560)*31)%257)-128)/64.0f;
            std::vector<std::unique_ptr<Graph>> graphs;
            for(bool routed:{false,true}) {
                graphs.push_back(build(backend,weights,text,4,"base4",routed,full));
                graphs.push_back(build(backend,weights,text,refill,"refill",routed,full));
                graphs.push_back(build(backend,weights,text,32,"full32",routed,full));
            }
            sync_gpu();
            for(int repeat=0;repeat<12;++repeat) {
                for(size_t ordinal=0;ordinal<graphs.size();++ordinal) {
                    const size_t index=repeat%2?graphs.size()-1-ordinal:ordinal;
                    auto & g=*graphs[index]; require(started<360,"graph cap"); ++started; counters();
                    const long before=freq(); sync_gpu(); const auto t0=Clock::now();
                    if(g.ids32) {
                        ggml_backend_tensor_set(g.ids32,g.select.data(),0,g.select.size()*sizeof(int32_t));
                        ggml_backend_tensor_set(g.ids64,g.scatter.data(),0,g.scatter.size()*sizeof(int64_t));
                    }
                    sync_gpu(); const auto t1=Clock::now();
                    launches.clear(); tracing=repeat==11; const int previous_routes=route_calls;
                    require(ggml_backend_graph_compute(backend,g.graph)==GGML_STATUS_SUCCESS,"operator compute");
                    sync_gpu(); const auto t2=Clock::now(); tracing=false;
                    const long after=freq();
                    require(route_calls-previous_routes==3,"three forced-MMQ decisions required");
                    std::vector<float> result(ggml_nelements(g.output));
                    ggml_backend_tensor_get(g.output,result.data(),0,result.size()*sizeof(float));
                    double repeat_max=0;
                    if(g.first.empty())g.first=result;
                    for(size_t i=0;i<result.size();++i) {
                        require(std::isfinite(result[i]),"nonfinite output");
                        repeat_max=std::max(repeat_max,std::abs(double(result[i])-g.first[i]));
                    }
                    const std::string id=std::to_string(text)+"_"+g.arm+"_"+g.path;
                    if(repeat==11) {
                        json trace=json::array();
                        for(const auto & l:launches)trace.push_back({{"function",l.function},
                            {"grid",{l.grid.x,l.grid.y,l.grid.z}},{"block",{l.block.x,l.block.y,l.block.z}},
                            {"shared_bytes",l.shared},{"status",l.status}});
                        require(!trace.empty(),"launch wrapping not exercised");
                        save(dir+"/"+id+".trace.json",trace);
                        save(dir+"/"+id+".selection.json",g.select);
                        std::ofstream raw(dir+"/"+id+".f32",std::ios::binary);
                        raw.write(reinterpret_cast<const char*>(result.data()),result.size()*sizeof(float));
                        require(bool(raw),"raw output write");
                    } else {
                        csv<<text<<','<<g.visual<<','<<text+g.visual<<','<<g.arm<<','<<g.path<<','<<repeat<<','<<(repeat<2)<<','
                            <<ms(t0,t1)<<','<<ms(t1,t2)<<','<<ms(t0,t2)<<','<<before<<','<<after<<','<<repeat_max<<'\n';
                        csv.flush(); require(bool(csv),"timing CSV write");
                    }
                    ++completed; counters();
                }
            }
        }
        csv.close(); require(started==360 && completed==360,"coverage");
        ggml_backend_buffer_free(buffer); ggml_free(ctx); ggml_backend_free(backend);
        save(dir+"/PROBE_COMPLETE.json",{{"status","COMPLETE_OPERATOR_ONLY"},{"graphs",completed}});
        std::cout<<"COMPLETE360operator/0fullmodel/train/FPGA\n"; return 0;
    } catch(const std::exception & e) {
        tracing=false; counters(); save(dir+"/PROBE_FAILURE.json",{{"error",e.what()}});
        std::cerr<<e.what()<<'\n'; return 1;
    }
}
