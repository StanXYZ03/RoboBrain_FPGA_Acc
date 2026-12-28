#include "native_ffn_gate_common.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "gguf.h"
#include <array>
#include <cstdlib>
#include <cupti.h>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>

namespace driver_trace {
using native_ffn::json;
std::mutex mutex;
json kernels=json::array();
size_t dropped=0;
bool trace_error=false;

void CUPTIAPI allocate(uint8_t** buffer,size_t* size,size_t* max_records){
    *size=256*1024;
    *max_records=0;
    *buffer=static_cast<uint8_t*>(std::malloc(*size));
    if(!*buffer)std::abort();
}

void CUPTIAPI complete(CUcontext context,uint32_t stream,uint8_t* buffer,size_t,size_t valid){
    std::lock_guard<std::mutex> lock(mutex);
    if(valid){
        CUpti_Activity* activity=nullptr;
        CUptiResult status;
        while((status=cuptiActivityGetNextRecord(buffer,valid,&activity))==CUPTI_SUCCESS){
            if(activity->kind!=CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL)continue;
            auto* k=reinterpret_cast<const CUpti_ActivityKernel6*>(activity);
            kernels.push_back({{"name",k->name},{"grid",{k->gridX,k->gridY,k->gridZ}},
                {"block",{k->blockX,k->blockY,k->blockZ}}, {"correlation_id",k->correlationId},
                {"stream",k->streamId},{"start",k->start},{"end",k->end}});
        }
        if(status!=CUPTI_ERROR_MAX_LIMIT_REACHED)trace_error=true;
    }
    size_t lost=0;
    if(cuptiActivityGetNumDroppedRecords(context,stream,&lost)!=CUPTI_SUCCESS)trace_error=true;
    dropped+=lost;
    std::free(buffer);
}

void checked(CUptiResult status){
    if(status==CUPTI_SUCCESS)return;
    const char* message=nullptr;
    cuptiGetResultString(status,&message);
    throw std::runtime_error(message?message:"CUPTI failure");
}

void clear(){
    checked(cuptiActivityFlushAll(0));
    std::lock_guard<std::mutex> lock(mutex);
    native_ffn::require(!trace_error&&dropped==0,"incomplete driver activity trace");
    kernels.clear();
}

void record(const std::string& path){
    checked(cuptiActivityFlushAll(0));
    std::lock_guard<std::mutex> lock(mutex);
    native_ffn::require(!trace_error&&dropped==0&&!kernels.empty(),"incomplete driver activity trace");
    native_ffn::save(path,kernels);
}
}

namespace repair {
using namespace native_ffn;
struct weights {ggml_tensor *gate,*up,*down,*norm,*slope,*bias;};
struct graph {
    ggml_context *ctx=nullptr;ggml_backend_buffer_t buffer=nullptr;ggml_cgraph *dag=nullptr;
    ggml_tensor *input=nullptr,*normalized=nullptr,*output=nullptr,*ids32=nullptr,*ids64=nullptr,*zero=nullptr;
    int n=0,k=0;std::string arm;std::vector<int32_t> ids;std::vector<int64_t> ids_long;std::vector<float> first;
    ~graph(){if(buffer)ggml_backend_buffer_free(buffer);if(ctx)ggml_free(ctx);}
};
std::unique_ptr<graph> build(ggml_backend_t backend,const weights&w,int n,int k,const std::string&arm,
        float epsilon,const std::vector<float>&input){
    auto g=std::make_unique<graph>();g->n=n;g->k=k;g->arm=arm;g->ctx=ggml_init({4<<20,nullptr,true});require(g->ctx,"graph context");
    g->input=ggml_new_tensor_2d(g->ctx,GGML_TYPE_F32,2560,n);ggml_set_input(g->input);
    g->normalized=ggml_mul(g->ctx,ggml_rms_norm(g->ctx,g->input,epsilon),w.norm);
    auto*x=g->normalized;
    if(k<32){
        g->ids=selected(n,k);g->ids_long.assign(g->ids.begin(),g->ids.end());
        g->ids32=ggml_new_tensor_1d(g->ctx,GGML_TYPE_I32,g->ids.size());
        g->ids64=ggml_new_tensor_1d(g->ctx,GGML_TYPE_I64,g->ids.size());
        ggml_set_input(g->ids32);ggml_set_input(g->ids64);x=ggml_get_rows(g->ctx,x,g->ids32);
    }
    auto*gate=ggml_mul_mat(g->ctx,w.gate,x);auto*up=ggml_mul_mat(g->ctx,w.up,x);
    auto*y=ggml_mul_mat(g->ctx,w.down,ggml_swiglu_split(g->ctx,gate,up));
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
    constexpr int warmups=0,repeats=0;
    int started=0,completed=0;
    auto counters=[&]{save(dir+"/COUNTERS.json",{{"operator_graphs_started",started},{"operator_graphs_completed",completed},
        {"full_model_calls",0},{"training_updates",0},{"FPGA_operations",0}});};
    try{
        driver_trace::checked(cuptiActivityRegisterCallbacks(driver_trace::allocate,driver_trace::complete));
        driver_trace::checked(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
        auto manifest=load(source+"/manifest.json");require(manifest.at("cases").size()==5,"five native inputs required");
        int graph_cap=0;
        for(const auto&c:manifest.at("cases")) {
            const int n=c.at("rows"),refill=c.at("refill_visual_rows");
            require(n>=68&&n<=72&&refill==(n==68?4:80-n),"frozen real shape");
            graph_cap+=(refill+2)*(1+warmups+repeats);
        }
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
        auto*a=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,2560);auto*b=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,2560);
        auto backend=ggml_backend_cuda_init(0);require(backend,"CUDA backend");
        auto buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);require(buffer,"selected weight allocation");
        ggml_backend_buffer_set_usage(buffer,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        std::ifstream file(model,std::ios::binary);require(bool(file),"read-only weight file");
        for(auto&t:metadata){const std::string part=t.at("part");std::vector<char> data(t.at("bytes").get<size_t>());
            const auto begin=Clock::now();
            file.seekg(t.at("offset").get<size_t>());file.read(data.data(),data.size());require(bool(file),"selected Q8 weight read");
            const auto loaded=Clock::now();
            ggml_backend_tensor_set(tensors.at(part),data.data(),0,data.size());sync();
            t["one_time_nx_gguf_read_ms"]=elapsed(begin,loaded);
            t["one_time_nx_weight_upload_ms"]=elapsed(loaded,Clock::now());}
        file.close();gguf_free(meta);
        auto slope=read<float>(source+"/slope.f32"),bias=read<float>(source+"/bias.f32");require(slope.size()==2560&&bias.size()==2560,"affine geometry");
        ggml_backend_tensor_set(a,slope.data(),0,2560*4);ggml_backend_tensor_set(b,bias.data(),0,2560*4);
        weights w{tensors.at("gate"),tensors.at("up"),tensors.at("down"),tensors.at("norm"),a,b};
        save(dir+"/METADATA.json",{{"weights",metadata},{"policy",policy},{"warmups",warmups},{"formal_repeats",repeats},
            {"graph_cap",graph_cap},{"RMS_epsilon",epsilon},{"weight_buffer_bytes",ggml_backend_buffer_get_size(buffer)},
            {"input_boundary","Actual NX native Q8 post-Attention residual;all32 visual Tokens preserved;original Attention/KV unchanged outside this isolated graph"},
            {"included","RMSNorm+norm weight;affine visual branch;gather;Q8 activation quantization;3MLP projections;SwiGLU;concat/scatter;dynamic indices upload"},
            {"excluded","scorer;residual add;Attention/KV;whole-model dispatch;new answer or energy measurement"}});
        std::ofstream csv(dir+"/runs.csv");csv<<"case_id,text_rows,visual_rows,arm,repeat,phase,index_upload_ms,compute_ms,service_ms,freq_before,freq_after\n"<<std::setprecision(17);
        for(const auto&c:manifest.at("cases")){
            const std::string cid=c.at("case_id");const int n=c.at("rows"),refill=c.at("refill_visual_rows");
            require(n>=68&&n<=72&&refill==(n==68?4:80-n),"frozen real shape");
            auto input=read<float>(source+"/"+cid+"_ffn_inp-15.f32");
            auto norm_ref=read<float>(source+"/"+cid+"_ffn_norm-15.f32");auto native_ref=read<float>(source+"/"+cid+"_ffn_out-15.f32");
            require(input.size()==size_t(n)*2560&&norm_ref.size()==input.size()&&native_ref.size()==input.size(),"real activation extent");
            std::vector<std::unique_ptr<graph>> graphs;
            graphs.push_back(build(backend,w,n,32,"full32",epsilon,input));
            for(int visual=0;visual<=refill;++visual) {
                graphs.push_back(build(backend,w,n,visual,"visual"+std::to_string(visual),epsilon,input));
            }
            std::vector<float> full_output;
            std::vector<float> refill_output;
            json results=json::array();
            for(int repeat=0;repeat<1+warmups+repeats;++repeat)for(size_t ordinal=0;ordinal<graphs.size();++ordinal){
                const size_t index=repeat%2?graphs.size()-1-ordinal:ordinal;auto&g=*graphs[index];
                require(started<graph_cap,"single-FFN graph cap");++started;
                const long before=freq();sync();const auto t0=Clock::now();
                if(g.ids32){ggml_backend_tensor_set(g.ids32,g.ids.data(),0,g.ids.size()*4);ggml_backend_tensor_set(g.ids64,g.ids_long.data(),0,g.ids_long.size()*8);}
                sync();const auto t1=Clock::now();
                route_rows=n-32+g.k;route_enabled=force_mmq;tracing=repeat==0;launches.clear();const int previous=forced;
                driver_trace::clear();
                const auto code=ggml_backend_graph_compute(backend,g.dag);sync();const auto t2=Clock::now();tracing=false;route_enabled=false;
                const auto stem=dir+"/"+cid+"_"+g.arm;
                driver_trace::record(stem+"_cupti.json");
                require(code==GGML_STATUS_SUCCESS&&forced-previous==(force_mmq?3:0),"unexpected Q8 dispatch policy");
                const long after=freq();
                if(repeat==0){
                    std::vector<float> output(n*2560);ggml_backend_tensor_get(g.output,output.data(),0,output.size()*4);
                    g.first=output;
                    std::vector<float> norm(n*2560);ggml_backend_tensor_get(g.normalized,norm.data(),0,norm.size()*4);
                    require(relative(norm,norm_ref)<=2e-5,"native RMSNorm replay mismatch");
                    if(g.k==32){
                        const double error=relative(output,native_ref);
                        if(force_mmq)require(error<=2e-5,"full native FFN replay mismatch");
                        full_output=output;
                        save(dir+"/"+cid+"_native_error.json",{{"relative_l2",error}});
                    }
                    else{
                        require(!full_output.empty(),"full native reference must run first");
                        std::vector<float> actual,reference,approx_actual,approx_ref;
                        for(auto row:g.ids)for(int j=0;j<2560;++j){actual.push_back(output[row*2560+j]);reference.push_back(full_output[row*2560+j]);}
                        for(int row=0;row<32;++row)if(std::find(g.ids.begin(),g.ids.end(),row)==g.ids.end())for(int j=0;j<2560;++j){
                            approx_actual.push_back(output[row*2560+j]);approx_ref.push_back(input[row*2560+j]*slope[j]+bias[j]);}
                        if(force_mmq)require(relative(actual,reference)<=2e-5,"selected branch replay mismatch");
                        require(relative(approx_actual,approx_ref)<=2e-5,"affine branch replay mismatch");
                    }
                    if(g.k==refill)refill_output=output;
                    raw(stem+".f32",output);raw(stem+"_normalized.f32",norm);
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
            require(!refill_output.empty(),"refill numerical reference missing");
            for(const auto&g:graphs){
                if(g->k==32)continue;
                std::vector<float> actual,reference;
                for(auto row:g->ids){
                    const auto start=row*2560;
                    actual.insert(actual.end(),g->first.begin()+start,g->first.begin()+start+2560);
                    reference.insert(reference.end(),refill_output.begin()+start,refill_output.begin()+start+2560);
                }
                results.push_back({{"arm",g->arm},{"selected_rows",g->ids.size()},
                    {"bit_exact_vs_refill",std::memcmp(actual.data(),reference.data(),actual.size()*sizeof(float))==0},
                    {"relative_l2_vs_refill",relative(actual,reference)}});
            }
            save(dir+"/"+cid+"_numeric.json",results);
            csv.flush();require(bool(csv),"operator CSV write");counters();
            std::cout<<cid<<": every remaining visual-row count measured"<<std::endl;
        }
        require(started==graph_cap&&completed==graph_cap,"operator coverage");csv.close();
        driver_trace::checked(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
        ggml_backend_buffer_free(buffer);ggml_free(ctx);ggml_backend_free(backend);
        save(dir+"/COMPLETE.json",{{"status","NATIVE_Q8_SINGLE_FFN_GATE_COMPLETE"},{"operator_graphs",completed}});return 0;
    }catch(const std::exception&e){route_enabled=false;tracing=false;counters();save(dir+"/CPP_FAILURE.json",{{"error",e.what()}});std::cerr<<e.what()<<'\n';return 1;}
}
