#include "generation_support.h"
#include "ffn_model_refill_registry.h"
#include "late_compaction.h"
#include "vision_graph_compaction.h"
#include <cuda_runtime_api.h>
#include <array>
#include <cstring>
#include <map>
#include <numeric>
#include <set>

namespace edge {
using namespace generation;
inline bool routing=false,compact=false;
inline int full_rows=0,packed_rows=0;
inline std::map<int64_t,int>decisions;
void check(bool value,const char*message){if(!value)throw std::runtime_error(message);}
void sync(){check(cudaDeviceSynchronize()==cudaSuccess,"CUDA synchronization");}
json read_json(const std::string&path){std::ifstream f(path);check(bool(f),"JSON open");json j;f>>j;return j;}
void save(const std::string&path,const json&value){std::ofstream f(path);f<<value.dump(2)<<'\n';check(bool(f),"JSON save");}
template<class T>std::vector<T>read_raw(const std::string&path){
    std::ifstream f(path,std::ios::binary|std::ios::ate);check(bool(f)&&f.tellg()>=0&&size_t(f.tellg())%sizeof(T)==0,"raw extent");
    std::vector<T>v(size_t(f.tellg())/sizeof(T));f.seekg(0);f.read(reinterpret_cast<char*>(v.data()),v.size()*sizeof(T));check(bool(f),"raw read");return v;
}
template<class T>bool exact(const std::vector<T>&a,const std::vector<T>&b){return a.size()==b.size()&&std::memcmp(a.data(),b.data(),a.size()*sizeof(T))==0;}
void cached_head(llama_context*ctx,std::vector<llama_token>&ids){
    std::array<llama_pos,4>pos={0,1,2,3};std::array<int32_t,4>counts={1,1,1,1};llama_seq_id seq=0;
    std::array<llama_seq_id*,4>sequences={&seq,&seq,&seq,&seq};std::array<int8_t,4>need{};
    llama_batch b={};b.n_tokens=4;b.token=ids.data();b.pos=pos.data();b.n_seq_id=counts.data();b.seq_id=sequences.data();b.logits=need.data();
    check(!llama_decode(ctx,b),"cached head");llama_synchronize(ctx);sync();
}
void suffix(llama_context*ctx,prefix&p){
    for(int offset=4;offset<p.n;offset+=128){const int n=std::min(128,p.n-offset);std::vector<llama_pos>positions(4*n);
        for(int a=0;a<4;++a)std::copy_n(p.pos.data()+a*p.n+offset,n,positions.data()+a*n);
        std::vector<int32_t>counts(n,1);llama_seq_id seq=0;std::vector<llama_seq_id*>ids(n,&seq);std::vector<int8_t>need(n,0);
        if(offset+n==p.n)need.back()=1;llama_batch b={};b.n_tokens=n;b.embd=p.values.data()+size_t(offset)*width;b.pos=positions.data();
        b.n_seq_id=counts.data();b.seq_id=ids.data();b.logits=need.data();check(!llama_decode(ctx,b),"suffix Prefill");}
}
// Same frozen geometric rule as the historical comparison, never a learned selector.
std::vector<int>uniform(int h,int w,int k){
    check(h>0&&w>0&&k>0&&k<=h*w,"uniform geometry");
    std::vector<int>out;int nr=0,nc=0;double best=1e100;
    for(int r=1;r<=h;++r)if(k%r==0&&k/r<=w){const int c=k/r;
        const double distance=std::round(std::abs(std::log(double(r*w)/double(c*h)))*1e12)/1e12;
        if(distance<best){best=distance;nr=r;nc=c;}}
    if(nr){for(int r=0;r<nr;++r)for(int c=0;c<nc;++c)out.push_back(((2*r+1)*h/(2*nr))*w+(2*c+1)*w/(2*nc));}
    else{nr=std::min({h,k,std::max((k+w-1)/w,int(std::nearbyint(std::sqrt(double(k*h)/w))))});
        for(int r=0;r<nr;++r){const int count=(r+1)*k/nr-r*k/nr;
            for(int c=0;c<count;++c)out.push_back(((2*r+1)*h/(2*nr))*w+(2*c+1)*w/(2*count));}}
    std::sort(out.begin(),out.end());check(int(out.size())==k&&std::adjacent_find(out.begin(),out.end())==out.end(),"uniform count");return out;
}
}
extern "C" bool real_mmq(ggml_type,int,int64_t,int64_t)asm("__real__Z24ggml_cuda_should_use_mmq9ggml_typeill");
extern "C" bool wrap_mmq(ggml_type,int,int64_t,int64_t)asm("__wrap__Z24ggml_cuda_should_use_mmq9ggml_typeill");
extern "C" bool wrap_mmq(ggml_type type,int cc,int64_t rows,int64_t experts){
    const bool eligible=edge::compact?edge::full_rows>=67&&edge::full_rows<=73&&(rows==edge::full_rows||rows==edge::packed_rows):rows==70||rows==126;
    if(edge::routing&&type==GGML_TYPE_Q8_0&&cc==720&&experts==0&&eligible){++edge::decisions[rows];return true;}
    return real_mmq(type,cc,rows,experts);
}

int main(int argc,char**argv){
    using namespace edge;
    if(argc==5&&std::string(argv[1])=="--uniform"){
        try{std::cout<<json(uniform(std::stoi(argv[2]),std::stoi(argv[3]),std::stoi(argv[4]))).dump()<<'\n';return 0;}
        catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
    if(argc!=5)return 2;const std::string model_path=argv[1],source=argv[2],request_path=argv[3],dir=argv[4];
    int requests=0,vision_calls=0,prefill_calls=0,ar_calls=0;
    auto counters=[&]{save(dir+"/COUNTERS.json",{{"requests",requests},{"vision_calls",vision_calls},{"prefill_calls",prefill_calls},
        {"autoregressive_calls",ar_calls},{"training_updates",0},{"FPGA_operations",0}});};
    try{
        auto request=read_json(request_path);const std::string profile=request.at("profile");
        check(profile=="quality_first"||profile=="early_k32"||profile=="latency_quality_tradeoff"||profile=="latency_first","profile");
        compact=profile!="quality_first";const int mode=profile=="latency_quality_tradeoff"?3:profile=="latency_first"?2:0;
        const int maximum=request.at("max_new_tokens"),warmup=request.at("warmup"),repeats=request.at("repeats");
        check(maximum>=2&&maximum<=32&&warmup>=1&&repeats>=3&&warmup+repeats<=16,"bounded repeat/output contract");
        const int cap=warmup+repeats;const auto config=read_json(source+"/RUNTIME.json");
        embeddings emb(model_path.c_str());ggml_backend_load_all();llama_backend_init();auto mp=llama_model_default_params();mp.n_gpu_layers=99;
        std::unique_ptr<llama_model,decltype(&llama_model_free)>model(llama_model_load_from_file(model_path.c_str(),mp),llama_model_free);
        check(bool(model)&&llama_model_n_embd_inp(model.get())==width,"model geometry");const auto*vocab=llama_model_get_vocab(model.get());
        check(llama_vocab_n_tokens(vocab)==vocab_size,"vocabulary");ffn_model_refill::initialize((source+"/affine_layers.f32").c_str());
        auto vp=mtmd_context_params_default();vp.use_gpu=true;vp.n_threads=4;vp.image_min_tokens=64;vp.image_max_tokens=96;
        vp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;vp.warmup=false;vision_split::configure(0,6,1,{0});
        std::unique_ptr<mtmd_context,decltype(&mtmd_free)>vision(mtmd_init_from_file(config.at("derived_file").get<std::string>().c_str(),model.get(),vp),mtmd_free);
        check(bool(vision)&&mtmd_decode_use_mrope(vision.get()),"vision geometry");
        auto cp=llama_context_default_params();cp.n_ctx=512;cp.n_batch=128;cp.n_ubatch=128;cp.n_seq_max=1;cp.n_threads=4;cp.n_threads_batch=4;
        cp.type_k=GGML_TYPE_F16;cp.type_v=GGML_TYPE_F16;cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;
        std::unique_ptr<llama_context,decltype(&llama_free)>ctx(llama_init_from_model(model.get(),cp),llama_free);check(bool(ctx),"language context");
        std::vector<llama_token>head={151644,872,198,151652};routing=false;ffn_model_refill::current=ffn_model_refill::full;
        ++prefill_calls;cached_head(ctx.get(),head);ffn_model_refill::current=ffn_model_refill::policy(mode);
        std::ofstream csv(dir+"/runs.csv"),answers(dir+"/answers.jsonl");
        csv<<std::setprecision(17)<<"profile,repeat,warmup,image_ms,processor_ms,vision_ms,assembly_ms,compaction_ms,prefill_ms,ttft_ms,decode_ms,postprocess_ms,end_to_end_ms,cleanup_ms,output_tokens,eog,truncated,original_groups,kept_groups,FFN_fallback\n";
        std::vector<std::vector<float>>reference_scores;std::vector<llama_token>reference_output;bool reference_eog=false;
        for(int repeat=0;repeat<cap;++repeat){
            sync();auto request_start=clock::now(),start=clock::now();
            check(llama_memory_seq_rm(llama_get_memory(ctx.get()),0,4,-1),"suffix cleanup");llama_synchronize(ctx.get());sync();
            check(llama_memory_seq_pos_max(llama_get_memory(ctx.get()),0)==3,"cached head position");const double cleanup_ms=ms(start);
            start=clock::now();auto decoded=mtmd_helper_bitmap_init_from_file(vision.get(),request.at("image").get<std::string>().c_str(),false);
            std::unique_ptr<mtmd_bitmap,decltype(&mtmd_bitmap_free)>bitmap(decoded.bitmap,mtmd_bitmap_free);check(bool(bitmap),"image decode");const double image_ms=ms(start);
            start=clock::now();const std::string content=std::string(mtmd_default_marker())+"\n"+request.at("prompt").get<std::string>();
            llama_chat_message message={"user",content.c_str()};std::vector<char>formatted(8192);
            const int length=llama_chat_apply_template(llama_model_chat_template(model.get(),nullptr),&message,1,true,formatted.data(),formatted.size());
            check(length>0&&length<int(formatted.size()),"bounded chat template");
            std::unique_ptr<mtmd_input_chunks,decltype(&mtmd_input_chunks_free)>chunks(mtmd_input_chunks_init(),mtmd_input_chunks_free);
            mtmd_input_text text={formatted.data(),size_t(length),true,true};const mtmd_bitmap*images[]={bitmap.get()};
            check(!mtmd_tokenize(vision.get(),chunks.get(),&text,images,1)&&mtmd_input_chunks_size(chunks.get())==3,"one-image processor");
            size_t hn=0;const auto*hi=mtmd_input_chunk_get_tokens_text(mtmd_input_chunks_get(chunks.get(),0),&hn);
            check(hn==4&&hi&&std::equal(head.begin(),head.end(),hi),"same cached head");
            const auto*chunk=mtmd_input_chunks_get(chunks.get(),1);const int g=mtmd_input_chunk_get_n_tokens(chunk);
            check(g>=64&&g<=96&&mtmd_helper_get_n_tokens(chunks.get())<=192,"edge geometry outside released scope");
            const auto*img=mtmd_input_chunk_get_tokens_image(chunk);check(img,"image token metadata");
            std::set<int>ys,xs;for(int i=0;i<g;++i){auto p=mtmd_image_tokens_get_decoder_pos(img,0,i);ys.insert(p.y);xs.insert(p.x);}
            const int h=ys.size(),w=xs.size();check(h*w==g,"rectangular token grid");
            std::vector<int>keep;if(compact)keep=uniform(h,w,32);else{keep.resize(g);std::iota(keep.begin(),keep.end(),0);}
            vision_split::configure(compact?2:0,6,g,keep);const double processor_ms=ms(start);
            sync();start=clock::now();++vision_calls;check(!mtmd_encode_chunk(vision.get(),chunk),"vision encode");sync();const double vision_ms=ms(start);
            start=clock::now();auto full=pack(chunks.get(),vision.get(),emb);const double assembly_ms=ms(start);
            start=clock::now();auto packed=compact?late_compaction::apply(full,keep):full;const double compaction_ms=ms(start);
            full_rows=packed.n-4;const bool fallback=mode!=0&&(full_rows<68||full_rows>72);
            packed_rows=mode&&!fallback?full_rows-32+ffn_model_refill::count(full_rows,ffn_model_refill::policy(mode)):0;
            decisions.clear();routing=true;sync();start=clock::now();prefill_calls+=(packed.n-4+127)/128;suffix(ctx.get(),packed);llama_synchronize(ctx.get());sync();
            const double prefill_ms=ms(start);routing=false;auto first=scores(ctx.get());const double ttft_ms=ms(request_start);start=clock::now();
            std::vector<std::vector<float>>values;values.push_back(std::move(first));std::vector<llama_token>output;auto current=greedy(values.back());bool eog=false;int decoded_tokens=0;
            while(true){if(llama_vocab_is_eog(vocab,current)){eog=true;break;}output.push_back(current);if(int(output.size())==maximum)break;
                check(++ar_calls<=cap*(maximum-1),"AR cap");llama_pos position=packed.next+decoded_tokens;int32_t count=1;llama_seq_id seq=0;llama_seq_id*id=&seq;int8_t need=1;
                llama_batch b={};b.n_tokens=1;b.token=&current;b.pos=&position;b.n_seq_id=&count;b.seq_id=&id;b.logits=&need;
                sync();check(!llama_decode(ctx.get(),b),"greedy decode");llama_synchronize(ctx.get());sync();values.push_back(scores(ctx.get()));current=greedy(values.back());++decoded_tokens;}
            sync();const double decode_ms=ms(start);start=clock::now();std::string answer;for(auto token:output)answer+=piece(vocab,token);
            const double postprocess_ms=ms(start),total_ms=ms(request_start);
            if(repeat==0){reference_scores=values;reference_output=output;reference_eog=eog;}
            else{check(output==reference_output&&eog==reference_eog&&values.size()==reference_scores.size(),"repeat changed");
                for(size_t i=0;i<values.size();++i)check(exact(values[i],reference_scores[i]),"repeat vocabulary changed");}
            json names=json::array();if(repeat==warmup)for(size_t i=0;i<values.size();++i){auto name="s"+std::to_string(i)+".f32";raw(dir+"/"+name,values[i]);names.push_back(name);}
            csv<<profile<<','<<repeat<<','<<(repeat<warmup)<<','<<image_ms<<','<<processor_ms<<','<<vision_ms<<','<<assembly_ms<<','<<compaction_ms<<','<<prefill_ms<<','<<ttft_ms<<','<<decode_ms<<','<<postprocess_ms<<','<<total_ms<<','<<cleanup_ms<<','<<output.size()<<','<<eog<<','<<(!eog)<<','<<g<<','<<keep.size()<<','<<fallback<<'\n';csv.flush();
            answers<<json{{"profile",profile},{"repeat",repeat},{"text",answer},{"output_tokens",output},{"eog",eog},{"truncated",!eog},
                {"repeat_bit_exact",true},{"scores",names},{"keep_groups",keep},{"matrix_rows",decisions},{"FFN_fallback",fallback}}.dump()<<'\n';answers.flush();
            check(bool(csv)&&bool(answers),"request records");++requests;counters();}
        check(requests==cap&&vision_calls==cap,"request cap");ctx.reset();vision.reset();model.reset();ffn_model_refill::release();
        save(dir+"/COMPLETE.json",{{"status","FROZEN_PROFILE_RUNTIME_COMPLETE"},{"official_accuracy",false}});return 0;
    }catch(const std::exception&e){routing=false;counters();save(dir+"/FAILURE.json",{{"error",e.what()}});std::cerr<<e.what()<<'\n';return 1;}
}
