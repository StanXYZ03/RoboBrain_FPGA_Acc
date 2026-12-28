#include "native_ffn_gate_common.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "gguf.h"
#include <array>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>

namespace repair {
using namespace native_ffn;
struct weights {ggml_tensor *gate,*up,*packed,*down,*norm,*slope,*bias;};
struct graph {
    ggml_context *ctx=nullptr;ggml_backend_buffer_t buffer=nullptr;ggml_cgraph *dag=nullptr;
    ggml_tensor *input=nullptr,*normalized=nullptr,*output=nullptr,*ids32=nullptr,*ids64=nullptr,*zero=nullptr;
    int n=0,k=0;bool fused=false;std::string arm;std::vector<int32_t> ids;std::vector<int64_t> ids_long;std::vector<float> first;
    ~graph(){if(buffer)ggml_backend_buffer_free(buffer);if(ctx)ggml_free(ctx);}
};
std::unique_ptr<graph> build(ggml_backend_t backend,const weights&w,int n,int k,const std::string&arm,
        float epsilon,const std::vector<float>&input,bool fused){
    auto g=std::make_unique<graph>();g->n=n;g->k=k;g->arm=arm;g->fused=fused;g->ctx=ggml_init({4<<20,nullptr,true});require(g->ctx,"graph context");
    g->input=ggml_new_tensor_2d(g->ctx,GGML_TYPE_F32,2560,n);ggml_set_input(g->input);
    g->normalized=ggml_mul(g->ctx,ggml_rms_norm(g->ctx,g->input,epsilon),w.norm);
    auto*x=g->normalized;
    if(k<32){
        g->ids=selected(n,k);g->ids_long.assign(g->ids.begin(),g->ids.end());
        g->ids32=ggml_new_tensor_1d(g->ctx,GGML_TYPE_I32,g->ids.size());
        g->ids64=ggml_new_tensor_1d(g->ctx,GGML_TYPE_I64,g->ids.size());
        ggml_set_input(g->ids32);ggml_set_input(g->ids64);x=ggml_get_rows(g->ctx,x,g->ids32);
    }
    ggml_tensor* nonlinear;
    if(fused){
        auto* packed=ggml_mul_mat(g->ctx,w.packed,x);
        nonlinear=ggml_swiglu(g->ctx,packed);
    }else{
        auto*gate=ggml_mul_mat(g->ctx,w.gate,x);
        auto*up=ggml_mul_mat(g->ctx,w.up,x);
        nonlinear=ggml_swiglu_split(g->ctx,gate,up);
    }
    auto*y=ggml_mul_mat(g->ctx,w.down,nonlinear);
    if(k<32){
        // Affine visual updates use the pre-RMSNorm residual, matching the proxy.
        auto*visual=ggml_view_2d(g->ctx,g->input,2560,32,g->input->nb[1],0);
        auto*approx=ggml_add(g->ctx,ggml_mul(g->ctx,visual,w.slope),w.bias);
        g->zero=ggml_new_tensor_2d(g->ctx,GGML_TYPE_F32,2560,n-32);ggml_set_input(g->zero);
        auto*destination=ggml_concat(g->ctx,approx,g->zero,1);
        y=ggml_set_rows(g->ctx,destination,y,g->ids64);
    }
    g->output=y;ggml_set_output(y);g->dag=ggml_new_graph_custom(g->ctx,128,false);ggml_build_forward_expand(g->dag,y);
    for(int i=0;i<ggml_graph_n_nodes(g->dag);++i)require(ggml_backend_supports_op(backend,ggml_graph_node(g->dag,i)),"unsupported GPU op");
    g->buffer=ggml_backend_alloc_ctx_tensors(g->ctx,backend);require(g->buffer,"operator graph allocation");
    ggml_backend_tensor_set(g->input,input.data(),0,input.size()*4);
    if(g->ids32){
        ggml_backend_tensor_set(g->ids32,g->ids.data(),0,g->ids.size()*4);
        ggml_backend_tensor_set(g->ids64,g->ids_long.data(),0,g->ids_long.size()*8);
        std::vector<float> zero(2560*(n-32),0);ggml_backend_tensor_set(g->zero,zero.data(),0,zero.size()*4);
    }return g;
}
}

int main(int argc,char**argv){
    using namespace native_ffn;using namespace repair;
    if(argc!=5)return 2;
    const std::string model=argv[1],source=argv[2],dir=argv[3],policy=argv[4];
    if(policy!="forced_mmq"&&policy!="stock")return 2;
    const bool force_mmq=policy=="forced_mmq";
    constexpr int warmups=15,repeats=63;
    int started=0,completed=0;
    auto counters=[&]{save(dir+"/COUNTERS.json",{{"operator_graphs_started",started},{"operator_graphs_completed",completed},
        {"full_model_calls",0},{"training_updates",0},{"FPGA_operations",0}});};
    try{
        auto manifest=load(source+"/manifest.json");require(manifest.at("cases").size()==5,"five native inputs required");
        const int graph_cap=5*4*(1+warmups+repeats);
        cudaDeviceProp device{};require(cudaGetDeviceProperties(&device,0)==cudaSuccess&&device.major==7&&device.minor==2,"NX sm72 required");
        save(dir+"/DEVICE.json",{{"name",device.name},{"shared_memory_per_block",device.sharedMemPerBlock},{"shared_memory_optin",device.sharedMemPerBlockOptin}});
        auto*meta=gguf_init_from_file(model.c_str(),{true,nullptr});require(meta,"original GGUF header");
        const auto key=gguf_find_key(meta,"qwen3vl.attention.layer_norm_rms_epsilon");require(key>=0,"native RMS epsilon metadata");
        const float epsilon=gguf_get_val_f32(meta,key);require(epsilon==manifest.at("rms_norm_eps").get<float>(),"RMS epsilon changed");
        auto*ctx=ggml_init({2<<20,nullptr,true});require(ctx,"weight metadata context");
        std::map<std::string,ggml_tensor*> tensors;json metadata=json::array();
        for(const std::string part:{"gate","up","down","norm"}){
            const std::string name="blk.15.ffn_"+part+".weight";const auto id=gguf_find_tensor(meta,name.c_str());require(id>=0,"missing original weight");
            const auto*ne=gguf_get_tensor_ne(meta,id);const auto type=gguf_get_tensor_type(meta,id);
            require(type==(part=="norm"?GGML_TYPE_F32:GGML_TYPE_Q8_0),"original weight format");
            require(ne[0]==(part=="down"?9728:2560)&&ne[1]==(part=="norm"?1:part=="down"?2560:9728)&&ne[2]==1&&ne[3]==1,"original FFN shape");
            auto*t=ggml_new_tensor_2d(ctx,type,ne[0],ne[1]);ggml_set_name(t,name.c_str());tensors[part]=t;
            metadata.push_back({{"part",part},{"name",name},{"offset",gguf_get_data_offset(meta)+gguf_get_tensor_offset(meta,id)},
                {"bytes",ggml_nbytes(t)},{"shape",{ne[0],ne[1]}},{"type",int(type)}});
        }
        auto*packed=ggml_new_tensor_2d(ctx,GGML_TYPE_Q8_0,2560,2*9728);
        ggml_set_name(packed,"blk.15.ffn_gate_up.packed.weight");
        const size_t gate_bytes=ggml_nbytes(tensors.at("gate"));
        require(ggml_nbytes(packed)==gate_bytes+ggml_nbytes(tensors.at("up")),"unchanged Q8 packed weight size");
        auto*a=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,2560);auto*b=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,2560);
        auto backend=ggml_backend_cuda_init(0);require(backend,"CUDA backend");
        auto buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);require(buffer,"selected weight allocation");
        ggml_backend_buffer_set_usage(buffer,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        std::ifstream file(model,std::ios::binary);require(bool(file),"read-only weight file");
        for(auto&t:metadata){const std::string part=t.at("part");std::vector<char> data(t.at("bytes").get<size_t>());
            const auto begin=Clock::now();
            file.seekg(t.at("offset").get<size_t>());file.read(data.data(),data.size());require(bool(file),"selected Q8 weight read");
            const auto loaded=Clock::now();
            double direct_ms=0,packed_ms=0;
            const auto upload = [&](ggml_tensor* target,size_t offset){
                const auto begin_upload=Clock::now();
                ggml_backend_tensor_set(target,data.data(),offset,data.size());
                sync();
                return elapsed(begin_upload,Clock::now());
            };
            // Both layouts read the same file ranges once. Each packed upload writes its final offset directly.
            if(part=="up")packed_ms=upload(packed,gate_bytes);
            direct_ms=upload(tensors.at(part),0);
            if(part=="gate")packed_ms=upload(packed,0);
            t["one_time_nx_gguf_read_ms"]=elapsed(begin,loaded);
            t["separate_nx_weight_upload_ms"]=direct_ms;
            t["packed_nx_weight_upload_ms"]=(part=="gate"||part=="up")?packed_ms:direct_ms;}
        file.close();gguf_free(meta);
        auto slope=read<float>(source+"/slope.f32"),bias=read<float>(source+"/bias.f32");require(slope.size()==2560&&bias.size()==2560,"affine geometry");
        ggml_backend_tensor_set(a,slope.data(),0,2560*4);ggml_backend_tensor_set(b,bias.data(),0,2560*4);
        weights w{tensors.at("gate"),tensors.at("up"),packed,tensors.at("down"),tensors.at("norm"),a,b};
        save(dir+"/METADATA.json",{{"weights",metadata},{"policy",policy},{"warmups",warmups},{"formal_repeats",repeats},
            {"graph_cap",graph_cap},{"RMS_epsilon",epsilon},{"weight_buffer_bytes",ggml_backend_buffer_get_size(buffer)},
            {"input_boundary","Actual NX native Q8 post-Attention residual;all32 visual Tokens preserved;original Attention/KV unchanged outside this isolated graph"},
            {"packed_gate_up_bytes",ggml_nbytes(packed)},{"runtime_weight_repack",false},
            {"included","RMSNorm+norm weight;affine visual branch;gather;Q8 activation quantization;MLP projections;SwiGLU;concat/scatter;dynamic indices upload"},
            {"excluded","scorer;residual add;Attention/KV;whole-model dispatch;new answer or energy measurement"}});
        std::ofstream csv(dir+"/runs.csv");csv<<"case_id,text_rows,visual_rows,arm,repeat,phase,index_upload_ms,compute_ms,service_ms,freq_before,freq_after\n"<<std::setprecision(17);
        for(const auto&c:manifest.at("cases")){
            const std::string cid=c.at("case_id");const int n=c.at("rows"),refill=c.at("refill_visual_rows");
            require(n>=68&&n<=72&&refill==(n==68?4:80-n),"frozen real shape");
            auto input=read<float>(source+"/"+cid+"_ffn_inp-15.f32");
            auto norm_ref=read<float>(source+"/"+cid+"_ffn_norm-15.f32");auto native_ref=read<float>(source+"/"+cid+"_ffn_out-15.f32");
            require(input.size()==size_t(n)*2560&&norm_ref.size()==input.size()&&native_ref.size()==input.size(),"real activation extent");
            std::vector<std::unique_ptr<graph>> graphs;
            for(int visual:{32,refill})for(bool fused:{false,true})
                graphs.push_back(build(backend,w,n,visual,fused?"packed":"separate",epsilon,input,fused));
            json results=json::array();
            for(int repeat=0;repeat<1+warmups+repeats;++repeat)for(size_t ordinal=0;ordinal<graphs.size();++ordinal){
                const size_t index=repeat%2?graphs.size()-1-ordinal:ordinal;auto&g=*graphs[index];
                require(started<graph_cap,"single-FFN graph cap");++started;
                const long before=freq();sync();const auto t0=Clock::now();
                if(g.ids32){ggml_backend_tensor_set(g.ids32,g.ids.data(),0,g.ids.size()*4);ggml_backend_tensor_set(g.ids64,g.ids_long.data(),0,g.ids_long.size()*8);}
                sync();const auto t1=Clock::now();
                route_rows=n-32+g.k;route_enabled=force_mmq;tracing=repeat==0;launches.clear();const int previous=forced;
                const auto code=ggml_backend_graph_compute(backend,g.dag);sync();const auto t2=Clock::now();tracing=false;route_enabled=false;
                require(code==GGML_STATUS_SUCCESS&&forced-previous==(force_mmq?(g.fused?2:3):0),"unexpected Q8 dispatch policy");
                const long after=freq();
                if(repeat==0){
                    std::vector<float> output(n*2560);ggml_backend_tensor_get(g.output,output.data(),0,output.size()*4);
                    g.first=output;
                    std::vector<float> norm(n*2560);ggml_backend_tensor_get(g.normalized,norm.data(),0,norm.size()*4);
                    require(relative(norm,norm_ref)<=2e-5,"native RMSNorm replay mismatch");
                    if(g.k==32&&!g.fused){
                        const double error=relative(output,native_ref);
                        if(force_mmq)require(error<=2e-5,"full native FFN replay mismatch");
                        save(dir+"/"+cid+"_native_error.json",{{"relative_l2",error}});
                    }
                    const auto stem=dir+"/"+cid+"_v"+std::to_string(g.k)+"_"+g.arm;
                    raw(stem+".f32",output);
                    save(stem+"_trace.json",launch_json());save(stem+"_ids.json",g.ids);
                }
                if(repeat==warmups+repeats){
                    std::vector<float> output(n*2560);ggml_backend_tensor_get(g.output,output.data(),0,output.size()*4);
                    require(std::memcmp(g.first.data(),output.data(),output.size()*sizeof(float))==0,"replay output changed");
                }
                const std::string phase=repeat==0?"gate":repeat<=warmups?"warmup":"formal";
                csv<<cid<<','<<n-32<<','<<g.k<<','<<g.arm<<','<<repeat<<','<<phase<<','<<elapsed(t0,t1)<<','<<elapsed(t1,t2)<<','
                    <<elapsed(t0,t2)<<','<<before<<','<<after<<'\n';
                ++completed;
            }
            for(size_t ordinal=0;ordinal<graphs.size();ordinal+=2){
                const auto& baseline=*graphs[ordinal];
                const auto& candidate=*graphs[ordinal+1];
                require(baseline.ids==candidate.ids,"gather or output order changed");
                const auto& actual=candidate.first;
                const auto& reference=baseline.first;
                const double error=relative(actual,reference);
                results.push_back({{"visual_rows",candidate.k},
                    {"bit_exact",std::memcmp(actual.data(),reference.data(),actual.size()*sizeof(float))==0},
                    {"relative_l2",error}});
            }
            save(dir+"/"+cid+"_numeric.json",results);
            csv.flush();require(bool(csv),"operator CSV write");counters();
            std::cout<<cid<<": packed and separate full/refill FFN measured"<<std::endl;
        }
        require(started==graph_cap&&completed==graph_cap,"operator coverage");csv.close();
        ggml_backend_buffer_free(buffer);ggml_free(ctx);ggml_backend_free(backend);
        save(dir+"/COMPLETE.json",{{"status","NATIVE_Q8_SINGLE_FFN_GATE_COMPLETE"},{"operator_graphs",completed}});return 0;
    }catch(const std::exception&e){route_enabled=false;tracing=false;counters();save(dir+"/CPP_FAILURE.json",{{"error",e.what()}});std::cerr<<e.what()<<'\n';return 1;}
}
