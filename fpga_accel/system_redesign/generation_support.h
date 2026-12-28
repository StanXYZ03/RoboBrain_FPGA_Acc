#pragma once
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "json.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace generation {
using json = nlohmann::json;
using clock = std::chrono::steady_clock;
constexpr int hidden=2560, width=10240, vocab_size=151936;
inline double ms(clock::time_point start) { return std::chrono::duration<double,std::milli>(clock::now()-start).count(); }
template<class T> void raw(const std::string &path,const std::vector<T> &values) {
    std::ofstream f(path,std::ios::binary); f.write(reinterpret_cast<const char*>(values.data()),values.size()*sizeof(T));
    if (!f) throw std::runtime_error("evidence write failed");
}
inline std::string freq() {
    std::ifstream f("/sys/devices/17000000.gv11b/devfreq/17000000.gv11b/cur_freq");
    std::string v; f>>v; return v.empty()?"unknown":v;
}
struct budget {
    int vision=0,prefill=0,decode=0,requests=0; std::string dir;
    void prefix(int calls) {
        if (++vision>136 || (prefill+=calls)>340) throw std::runtime_error("prefix cap exceeded");
    }
    void token() { if (++decode>1536) throw std::runtime_error("autoregressive cap exceeded"); }
    ~budget() {
        std::ofstream f(dir+"/COUNTERS.json");
        f<<json{{"vision_calls",vision},{"prefill_language_calls",prefill},{"autoregressive_calls",decode},
                {"completed_requests",requests},{"training_updates",0},{"FPGA_operations",0}}.dump(2)<<'\n';
    }
};
struct embeddings {
    std::unique_ptr<gguf_context,decltype(&gguf_free)> meta;
    std::ifstream file; size_t offset,row_bytes;
    embeddings(const char *path):meta(gguf_init_from_file(path,{true,nullptr}),gguf_free),file(path,std::ios::binary) {
        if(!meta||!file) throw std::runtime_error("GGUF unavailable");
        const auto arch=gguf_find_key(meta.get(),"general.architecture");
        if(arch<0||std::string(gguf_get_val_str(meta.get(),arch))!="qwen3vl"||gguf_find_key(meta.get(),"qwen3vl.embedding_scale")>=0)
            throw std::runtime_error("architecture/scale requires review");
        auto i=gguf_find_tensor(meta.get(),"token_embd.weight");
        if(i<0||gguf_get_tensor_type(meta.get(),i)!=GGML_TYPE_Q8_0) throw std::runtime_error("embedding format differs");
        const auto *s=gguf_get_tensor_ne(meta.get(),i);
        if(s[0]!=hidden||s[1]!=vocab_size||s[2]!=1||s[3]!=1) throw std::runtime_error("embedding shape differs");
        offset=gguf_get_data_offset(meta.get())+gguf_get_tensor_offset(meta.get(),i);
        row_bytes=ggml_row_size(GGML_TYPE_Q8_0,hidden);
        if(row_bytes!=2720) throw std::runtime_error("embedding row bytes differ");
    }
    void read(llama_token id,float *dst) {
        if(id<0||id>=vocab_size) throw std::runtime_error("invalid text ID");
        std::vector<uint8_t> data(row_bytes); file.seekg(offset+uint64_t(id)*row_bytes);
        file.read(reinterpret_cast<char*>(data.data()),data.size());
        if(!file) throw std::runtime_error("short embedding read");
        ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(data.data(),dst,hidden);
    }
};
struct prefix {
    int n=0,image_tokens=0,text_tokens=0; llama_pos next=0;
    std::vector<float> values; std::vector<llama_pos> pos; std::vector<llama_token> text_ids;
};
inline prefix pack(const mtmd_input_chunks *chunks,mtmd_context *vision,embeddings &emb) {
    prefix out; out.n=int(mtmd_helper_get_n_tokens(chunks));
    if(out.n<1||out.n>192||mtmd_input_chunks_size(chunks)!=3) throw std::runtime_error("prefix shape outside scope");
    out.values.assign(out.n*width,0); out.pos.assign(out.n*4,0); int row=0;
    for(size_t c=0;c<3;++c) {
        const auto *chunk=mtmd_input_chunks_get(chunks,c); int n=int(mtmd_input_chunk_get_n_tokens(chunk));
        if(row+n>out.n) throw std::runtime_error("chunk exceeds prefix");
        if(mtmd_input_chunk_get_type(chunk)==MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t count=0; const auto *ids=mtmd_input_chunk_get_tokens_text(chunk,&count);
            if(count!=size_t(n)||c==1) throw std::runtime_error("text layout differs");
            for(int j=0;j<n;++j) {
                emb.read(ids[j],out.values.data()+(row+j)*width); out.text_ids.push_back(ids[j]);
                for(int a=0;a<3;++a) out.pos[a*out.n+row+j]=out.next+j;
            }
            out.text_tokens+=n;
        } else {
            if(c!=1||mtmd_input_chunk_get_type(chunk)!=MTMD_INPUT_CHUNK_TYPE_IMAGE||n<64||n>96||mtmd_decode_use_non_causal(vision,chunk))
                throw std::runtime_error("image layout outside scope");
            const auto *image=mtmd_input_chunk_get_tokens_image(chunk); const float *x=mtmd_get_output_embd(vision);
            if(!image||!x) throw std::runtime_error("missing image features");
            std::copy(x,x+n*width,out.values.begin()+row*width);
            for(int j=0;j<n;++j) {
                auto p=mtmd_image_tokens_get_decoder_pos(image,out.next,j);
                out.pos[row+j]=p.t; out.pos[out.n+row+j]=p.y; out.pos[2*out.n+row+j]=p.x; out.pos[3*out.n+row+j]=p.z;
            }
            out.image_tokens=n;
        }
        out.next+=mtmd_input_chunk_get_n_pos(chunk); row+=n;
    }
    if(row!=out.n) throw std::runtime_error("assembled row count differs");
    return out;
}
inline void decode_prefix(llama_context *ctx,prefix &p) {
    for(int offset=0;offset<p.n;offset+=128) {
        int n=std::min(128,p.n-offset); std::vector<llama_pos> pos(4*n);
        for(int a=0;a<4;++a) std::copy(p.pos.begin()+a*p.n+offset,p.pos.begin()+a*p.n+offset+n,pos.begin()+a*n);
        std::vector<int32_t> counts(n,1); llama_seq_id seq=0; std::vector<llama_seq_id*> ids(n,&seq);
        std::vector<int8_t> outputs(n,0); if(offset+n==p.n) outputs.back()=1;
        llama_batch b={}; b.n_tokens=n; b.embd=p.values.data()+offset*width; b.pos=pos.data();
        b.n_seq_id=counts.data(); b.seq_id=ids.data(); b.logits=outputs.data();
        if(llama_decode(ctx,b)) throw std::runtime_error("packed prefix decode failed");
    }
}
inline std::vector<float> scores(llama_context *ctx) {
    const float *p=llama_get_logits_ith(ctx,-1); if(!p) throw std::runtime_error("missing logits");
    std::vector<float> values(p,p+vocab_size);
    for(float v:values) if(!std::isfinite(v)) throw std::runtime_error("nonfinite logits");
    return values;
}
inline llama_token greedy(const std::vector<float> &v) { return std::max_element(v.begin(),v.end())-v.begin(); }
inline std::string piece(const llama_vocab *v,llama_token token) {
    std::vector<char> text(256); int n=llama_token_to_piece(v,token,text.data(),text.size(),0,false);
    if(n<0) { text.resize(-n); n=llama_token_to_piece(v,token,text.data(),text.size(),0,false); }
    if(n<0) throw std::runtime_error("token rendering failed");
    return {text.data(),size_t(n)};
}
} // namespace generation
