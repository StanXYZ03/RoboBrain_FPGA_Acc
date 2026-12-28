#include "generation_support.h"
#include <array>
#include <cstring>

namespace cache_probe {
using namespace generation;
struct counters {
    int vision=0,prefill=0,decode=0,requests=0,cold=0;
    std::string dir;
    void language(int n) {if(prefill+n>110) throw std::runtime_error("prefix budget");prefill+=n;}
    void request(int n) {if(vision>=48) throw std::runtime_error("vision budget");language(n);++vision;}
    void token() {if(decode>=1632) throw std::runtime_error("decode budget");++decode;}
    ~counters() {
        std::ofstream f(dir+"/COUNTERS.json");
        f<<json{{"vision_calls",vision},{"prefill_language_calls",prefill},{"autoregressive_calls",decode},
            {"completed_requests",requests},{"cold_prefix_initializations",cold},{"training_updates",0},{"FPGA_operations",0}}.dump(2)<<'\n';
    }
};

void head_init(llama_context *ctx,std::vector<llama_token> &head,counters &count) {
    llama_synchronize(ctx);llama_memory_clear(llama_get_memory(ctx),true);llama_synchronize(ctx);
    std::array<llama_pos,4> positions={0,1,2,3};std::array<int32_t,4> numbers={1,1,1,1};
    llama_seq_id seq=0;std::array<llama_seq_id*,4> ids={&seq,&seq,&seq,&seq};std::array<int8_t,4> logits={0,0,0,0};
    llama_batch b={};b.n_tokens=4;b.token=head.data();b.pos=positions.data();b.n_seq_id=numbers.data();b.seq_id=ids.data();b.logits=logits.data();
    count.language(1);++count.cold;
    if(llama_decode(ctx,b)) throw std::runtime_error("head initialization");
    llama_synchronize(ctx);
    if(llama_memory_seq_pos_min(llama_get_memory(ctx),0)!=0||llama_memory_seq_pos_max(llama_get_memory(ctx),0)!=3)
        throw std::runtime_error("head cache shape");
}

void suffix_fused(llama_context *ctx,prefix &p) {
    for(int offset=4;offset<p.n;offset+=128) {
        int n=std::min(128,p.n-offset);std::vector<llama_pos> pos(4*n);
        for(int a=0;a<4;++a) std::copy(p.pos.begin()+a*p.n+offset,p.pos.begin()+a*p.n+offset+n,pos.begin()+a*n);
        std::vector<int32_t> counts(n,1);llama_seq_id seq=0;std::vector<llama_seq_id*> ids(n,&seq);std::vector<int8_t> logits(n,0);logits.back()=1;
        llama_batch b={};b.n_tokens=n;b.embd=p.values.data()+offset*width;b.pos=pos.data();b.n_seq_id=counts.data();b.seq_id=ids.data();b.logits=logits.data();
        llama_synchronize(ctx);
        if(llama_decode(ctx,b)) throw std::runtime_error("fused suffix");
        llama_synchronize(ctx);
    }
}
}

int main(int argc,char **argv) {
    if(argc!=5) return 2;
    using namespace generation;
    cache_probe::counters count;count.dir=argv[4];
    try {
        std::ifstream manifest_file(argv[3]);json manifest;manifest_file>>manifest;
        auto cases=manifest.at("cases");auto head=manifest.at("static_head").get<std::vector<llama_token>>();
        if(cases.size()!=4||head.size()!=4) throw std::runtime_error("frozen case scope");
        embeddings emb(argv[1]);ggml_backend_load_all();llama_backend_init();
        auto mp=llama_model_default_params();mp.n_gpu_layers=99;
        std::unique_ptr<llama_model,decltype(&llama_model_free)> model(llama_model_load_from_file(argv[1],mp),llama_model_free);
        if(!model||llama_model_n_embd_inp(model.get())!=width) throw std::runtime_error("model geometry");
        auto cp=llama_context_default_params();cp.n_ctx=512;cp.n_batch=128;cp.n_ubatch=128;cp.n_seq_max=1;
        cp.n_threads=4;cp.n_threads_batch=4;cp.type_k=GGML_TYPE_F16;cp.type_v=GGML_TYPE_F16;cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;
        std::unique_ptr<llama_context,decltype(&llama_free)> ctx(llama_init_from_model(model.get(),cp),llama_free);
        auto vp=mtmd_context_params_default();vp.use_gpu=true;vp.n_threads=4;vp.image_min_tokens=64;vp.image_max_tokens=96;
        vp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;vp.warmup=false;
        std::unique_ptr<mtmd_context,decltype(&mtmd_free)> vision(mtmd_init_from_file(argv[2],model.get(),vp),mtmd_free);
        if(!ctx||!vision||!mtmd_decode_use_mrope(vision.get())) throw std::runtime_error("contexts");
        const auto *vocab=llama_model_get_vocab(model.get());
        if(llama_vocab_n_tokens(vocab)!=vocab_size) throw std::runtime_error("vocabulary");
        std::ofstream rows(count.dir+"/runs.csv"),answers(count.dir+"/answers.jsonl");
        rows<<std::setprecision(12)<<"case_id,kind,mode,repeat,warmup,image_tokens,text_tokens,prefix_positions,next_position,prefill_calls,decode_calls,output_tokens,eog,truncated,image_ms,processor_ms,prefix_ms,assembly_ms,ttft_ms,decode_ms,postprocess_ms,end_to_end_ms,cleanup_ms,cold_init_ms,cold_request_with_init_ms,cache_bit_exact,frequency_before,frequency_after\n";
        bool ready=false;std::array<bool,3> initialized={true,false,false};
        const std::array<std::string,3> names={"native","cached_native","cached_fused"};
        for(size_t ci=0;ci<cases.size();++ci) {
            const auto &item=cases[ci];std::string id=item.at("case_id"),kind=item.at("kind"),question=item.at("prompt"),image_path=item.at("image");
            int cap=item.at("max_new_tokens");
            if(cap!=(kind=="description"?128:4)) throw std::runtime_error("output cap");
            std::vector<std::vector<float>> reference;std::vector<llama_token> ref_tokens;
            for(int repeat=0;repeat<4;++repeat) {
                std::array<int,3> order={0,1,2};if(repeat) std::rotate(order.begin(),order.begin()+(repeat+ci)%3,order.end());
                for(int mode:order) {
                    double cold_ms=0.;
                    if(mode&&!initialized[mode]) {
                        auto start=clock::now();cache_probe::head_init(ctx.get(),head,count);cold_ms=ms(start);
                        initialized[mode]=true;ready=true;
                    }
                    if(!mode) {
                        llama_synchronize(ctx.get());llama_memory_clear(llama_get_memory(ctx.get()),true);llama_synchronize(ctx.get());ready=false;
                        if(llama_memory_seq_pos_max(llama_get_memory(ctx.get()),0)!=-1) throw std::runtime_error("native cache not empty");
                    }
                    std::string before=freq();llama_synchronize(ctx.get());auto request_start=clock::now(),start=clock::now();double cleanup_ms=0.;
                    if(mode) {
                        if(!ready||!llama_memory_seq_rm(llama_get_memory(ctx.get()),0,4,-1)) throw std::runtime_error("cache invalidation");
                        llama_synchronize(ctx.get());
                        if(llama_memory_seq_pos_min(llama_get_memory(ctx.get()),0)!=0||llama_memory_seq_pos_max(llama_get_memory(ctx.get()),0)!=3) throw std::runtime_error("stale image or question cache");
                        cleanup_ms=ms(start);
                    }
                    start=clock::now();auto image=mtmd_helper_bitmap_init_from_file(vision.get(),image_path.c_str(),false);
                    std::unique_ptr<mtmd_bitmap,decltype(&mtmd_bitmap_free)> bitmap(image.bitmap,mtmd_bitmap_free);
                    if(!bitmap) throw std::runtime_error("image decode");double image_ms=ms(start);start=clock::now();
                    std::string content=std::string(mtmd_default_marker())+"\n"+question;
                    llama_chat_message message={"user",content.c_str()};std::vector<char> prompt(8192);
                    int length=llama_chat_apply_template(llama_model_chat_template(model.get(),nullptr),&message,1,true,prompt.data(),prompt.size());
                    if(length<=0||length>=int(prompt.size())) throw std::runtime_error("prompt size");
                    std::unique_ptr<mtmd_input_chunks,decltype(&mtmd_input_chunks_free)> chunks(mtmd_input_chunks_init(),mtmd_input_chunks_free);
                    mtmd_input_text text={prompt.data(),size_t(length),true,true};const mtmd_bitmap *images[]={bitmap.get()};
                    if(mtmd_tokenize(vision.get(),chunks.get(),&text,images,1)||mtmd_input_chunks_size(chunks.get())!=3) throw std::runtime_error("tokenization");
                    size_t size=0;const auto *head_chunk=mtmd_input_chunks_get(chunks.get(),0);const auto *ids=mtmd_input_chunk_get_tokens_text(head_chunk,&size);
                    if(size!=4||!ids||!std::equal(head.begin(),head.end(),ids)) throw std::runtime_error("prefix identity mismatch");
                    int image_tokens=0,text_tokens=0;
                    for(size_t c=0;c<3;++c) {
                        const auto *chunk=mtmd_input_chunks_get(chunks.get(),c);int n=int(mtmd_input_chunk_get_n_tokens(chunk));
                        if(c==1) {if(mtmd_input_chunk_get_type(chunk)!=MTMD_INPUT_CHUNK_TYPE_IMAGE||n<64||n>96) throw std::runtime_error("image budget");image_tokens=n;}
                        else {if(mtmd_input_chunk_get_type(chunk)!=MTMD_INPUT_CHUNK_TYPE_TEXT||n<1) throw std::runtime_error("text chunks");text_tokens+=n;}
                    }
                    const int total=image_tokens+text_tokens,calls=mode==0?3:(mode==1?2:(total-4+127)/128);
                    if(total>192) throw std::runtime_error("prefix scope");double processor_ms=ms(start),assembly_ms=0.;
                    count.request(calls);llama_pos next=mode?4:0;prefix packed;
                    llama_synchronize(ctx.get());start=clock::now();
                    if(mode==2) {
                        if(mtmd_encode_chunk(vision.get(),mtmd_input_chunks_get(chunks.get(),1))) throw std::runtime_error("vision encoding");
                        auto assembly=clock::now();packed=pack(chunks.get(),vision.get(),emb);assembly_ms=ms(assembly);
                        cache_probe::suffix_fused(ctx.get(),packed);next=packed.next;
                    } else {
                        for(size_t c=mode?1:0;c<3;++c)
                            if(mtmd_helper_eval_chunk_single(vision.get(),ctx.get(),mtmd_input_chunks_get(chunks.get(),c),next,0,128,c==2,&next)) throw std::runtime_error("native chunk");
                    }
                    llama_synchronize(ctx.get());double prefix_ms=ms(start);ready=true;
                    if(next!=mtmd_helper_get_n_pos(chunks.get())||llama_memory_seq_pos_max(llama_get_memory(ctx.get()),0)+1!=next) throw std::runtime_error("continuation position");
                    auto values=scores(ctx.get());llama_token current=greedy(values);double ttft_ms=ms(request_start);
                    std::vector<std::vector<float>> full_scores={values};std::vector<llama_token> output;json steps=json::array();bool eog=false;
                    llama_synchronize(ctx.get());auto decode_start=clock::now();int decode_calls=0;
                    while(true) {
                        if(llama_vocab_is_eog(vocab,current)) {eog=true;break;}
                        output.push_back(current);if(int(output.size())==cap) break;
                        llama_pos position=next+decode_calls;int32_t n=1;llama_seq_id seq=0;llama_seq_id *seqs=&seq;int8_t need=1;
                        llama_batch b={};b.n_tokens=1;b.token=&current;b.pos=&position;b.n_seq_id=&n;b.seq_id=&seqs;b.logits=&need;
                        count.token();llama_synchronize(ctx.get());auto token_start=clock::now();
                        if(llama_decode(ctx.get(),b)) throw std::runtime_error("decode");
                        llama_synchronize(ctx.get());double compute_ms=ms(token_start);values=scores(ctx.get());llama_token chosen=greedy(values);
                        steps.push_back({{"step",decode_calls},{"input",current},{"next",chosen},{"position",position},{"compute_ms",compute_ms}});
                        ++decode_calls;current=chosen;full_scores.push_back(values);
                    }
                    llama_synchronize(ctx.get());double decode_ms=ms(decode_start);start=clock::now();std::string answer;
                    for(auto token:output) answer+=piece(vocab,token);
                    double post_ms=ms(start),total_ms=ms(request_start);std::string after=freq();
                    bool exact=false;
                    if(mode==0&&repeat==0) {reference=full_scores;ref_tokens=output;}
                    if(mode==1) {
                        exact=ref_tokens==output&&reference.size()==full_scores.size();
                        for(size_t s=0;exact&&s<reference.size();++s) exact=std::memcmp(reference[s].data(),full_scores[s].data(),vocab_size*sizeof(float))==0;
                    }
                    std::string stem=id+"_"+names[mode]+"_"+std::to_string(repeat);
                    const bool save=repeat==1||(mode==0&&repeat==0)||(mode==1&&!exact);
                    if(save) {
                        for(size_t s=0;s<full_scores.size();++s) raw(count.dir+"/"+stem+"_s"+std::to_string(s)+".f32",full_scores[s]);
                        if(mode!=2) packed=pack(chunks.get(),vision.get(),emb);
                        raw(count.dir+"/"+stem+"_input.f32",packed.values);raw(count.dir+"/"+stem+"_pos.i32",packed.pos);raw(count.dir+"/"+stem+"_text.i32",packed.text_ids);
                        std::ofstream p(count.dir+"/"+stem+"_prompt.txt");p.write(prompt.data(),length);
                    }
                    rows<<id<<','<<kind<<','<<names[mode]<<','<<repeat<<','<<(repeat==0)<<','<<image_tokens<<','<<text_tokens<<','<<total<<','<<next<<','<<calls<<','<<decode_calls<<','<<output.size()<<','<<eog<<','<<(!eog)<<','<<image_ms<<','<<processor_ms<<','<<prefix_ms<<','<<assembly_ms<<','<<ttft_ms<<','<<decode_ms<<','<<post_ms<<','<<total_ms<<','<<cleanup_ms<<','<<cold_ms<<','<<total_ms+cold_ms<<','<<exact<<','<<before<<','<<after<<'\n';
                    answers<<json{{"case_id",id},{"kind",kind},{"mode",names[mode]},{"repeat",repeat},{"output_tokens",output},{"text",answer},{"eog",eog},{"truncated",!eog},{"steps",steps},{"saved_full_scores",save?int(full_scores.size()):0}}.dump()<<'\n';
                    rows.flush();answers.flush();if(!rows||!answers) throw std::runtime_error("record writing");++count.requests;
                    if(mode==1&&!exact) throw std::runtime_error("cached native full-score gate failed;stop before more experiments");
                }
            }
            std::cout<<"CASE "<<ci+1<<"/4 complete;3arms,1warm+3formal"<<std::endl;
        }
        if(count.requests!=48||count.vision!=48||count.cold!=2) throw std::runtime_error("completed scope");
        return 0;
    } catch(const std::exception &e) {
        std::ofstream f(count.dir+"/CPP_FAILURE.txt");f<<e.what()<<'\n';std::cerr<<"CACHE_FAIL "<<e.what()<<std::endl;return 1;
    }
}
