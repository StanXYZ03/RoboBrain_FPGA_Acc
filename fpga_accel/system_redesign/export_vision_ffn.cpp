#include "gguf.h"
#include "ggml.h"
#include "json.hpp"
#include <array>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <set>
#include <stdexcept>
#include <vector>

using json=nlohmann::json;
using gguf_ptr=std::unique_ptr<gguf_context,decltype(&gguf_free)>;
constexpr size_t blocks_per_chunk=4096;

std::vector<uint8_t>kv_bytes(const gguf_context*source){
    gguf_ptr copy(gguf_init_empty(),gguf_free);gguf_set_kv(copy.get(),source);
    std::vector<uint8_t>bytes(gguf_get_meta_size(copy.get()));gguf_get_meta_data(copy.get(),bytes.data());return bytes;
}
void read_at(std::ifstream&f,uint64_t offset,void*dst,size_t n){
    f.clear();f.seekg(offset);f.read(static_cast<char*>(dst),n);if(!f)throw std::runtime_error("short tensor read");
}
void pad_to(std::ofstream&f,uint64_t target){
    const auto position=f.tellp();if(position<0||uint64_t(position)>target)throw std::runtime_error("output overlap");
    std::array<char,4096>zeros{};uint64_t remaining=target-uint64_t(position);
    while(remaining){const size_t n=std::min<uint64_t>(remaining,zeros.size());f.write(zeros.data(),n);remaining-=n;}
    if(!f)throw std::runtime_error("padding write");
}

int self_test(){
    std::unique_ptr<ggml_context,decltype(&ggml_free)>cpu(ggml_init({1024*1024,nullptr,true}),ggml_free);
    if(!cpu)throw std::runtime_error("CPU tables");
    std::array<uint8_t,8*34>raw{};std::array<float,256>values{};std::array<ggml_fp16_t,256>half{};
    const auto dequant=ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float;uint64_t checked=0;
    for(uint32_t bits=0;bits<65536;++bits){
        if((bits&0x7c00)==0x7c00)continue;const uint16_t scale_bits=bits;ggml_fp16_t scale;std::memcpy(&scale,&scale_bits,2);
        for(size_t i=0;i<256;++i){const int8_t q=int(i)-128;const size_t b=i/32;std::memcpy(raw.data()+b*34,&scale,2);std::memcpy(raw.data()+b*34+2+i%32,&q,1);}
        dequant(raw.data(),values.data(),256);ggml_fp32_to_fp16_row(values.data(),half.data(),256);const float s=ggml_fp16_to_fp32(scale);
        for(size_t i=0;i<256;++i){const auto expected=ggml_fp32_to_fp16(s*float(int(i)-128));if(std::memcmp(&expected,&half[i],2))throw std::runtime_error("exhaustive reconstruction mismatch");++checked;}
    }
    std::cout<<json{{"status","PASS_ALL_FINITE_FP16_SCALES_ALL_INT8_VALUES"},{"checked_values",checked},{"model_calls",0}}.dump()<<std::endl;return 0;
}

int main(int argc,char**argv){
    if(argc==2&&std::string(argv[1])=="--self-test"){try{return self_test();}catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}}
    if(argc!=5)return 2;
    try{
        const std::filesystem::path src=argv[1],dst=argv[2];
        if(std::filesystem::exists(dst)||src==dst)throw std::runtime_error("destination must be new");
        std::ifstream sf(argv[3]);json spec;sf>>spec;
        if(spec.at("expected_source_bytes")!=453974336||spec.at("expected_output_bytes")!=642718016||spec.at("selected_tensor_names").size()!=48)
            throw std::runtime_error("fixed export scope");
        std::set<std::string>names=spec.at("selected_tensor_names").get<std::set<std::string>>(),expected;
        for(int i=0;i<24;++i)for(const auto*s:{"ffn_up","ffn_down"})expected.insert("v.blk."+std::to_string(i)+"."+s+".weight");
        if(names!=expected)throw std::runtime_error("reviewed FFN list differs");
        gguf_ptr input(gguf_init_from_file(argv[1],{true,nullptr}),gguf_free),output(gguf_init_from_file(argv[1],{true,nullptr}),gguf_free);
        if(!input||!output||gguf_get_n_tensors(input.get())!=316||std::filesystem::file_size(src)!=453974336)throw std::runtime_error("source header");
        std::unique_ptr<ggml_context,decltype(&ggml_free)>cpu(ggml_init({1024*1024,nullptr,true}),ggml_free);
        if(!cpu)throw std::runtime_error("CPU tables");
        for(const auto&name:names){
            auto id=gguf_find_tensor(input.get(),name.c_str());
            if(id<0||gguf_get_tensor_type(input.get(),id)!=GGML_TYPE_Q8_0)throw std::runtime_error("selected source format");
            gguf_set_tensor_type(output.get(),name.c_str(),GGML_TYPE_F16);
        }
        if(kv_bytes(input.get())!=kv_bytes(output.get()))throw std::runtime_error("metadata changed");
        if(!gguf_write_to_file(output.get(),argv[2],true))throw std::runtime_error("header write");
        std::ifstream source(argv[1],std::ios::binary);std::ofstream target(argv[2],std::ios::binary|std::ios::app);
        if(!source||!target)throw std::runtime_error("streams");
        target.seekp(0,std::ios::end);
        std::vector<uint8_t>raw(blocks_per_chunk*34),copied(1024*1024);
        std::vector<float>fp32(blocks_per_chunk*32);std::vector<ggml_fp16_t>fp16(blocks_per_chunk*32);
        const auto dequant=ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float;const auto src_data=gguf_get_data_offset(input.get());
        for(int64_t i=0;i<316;++i){
            const std::string name=gguf_get_tensor_name(input.get(),i);const uint64_t source_offset=src_data+gguf_get_tensor_offset(input.get(),i);
            pad_to(target,gguf_get_data_offset(output.get())+gguf_get_tensor_offset(output.get(),i));
            if(names.count(name)){
                const auto*ne=gguf_get_tensor_ne(input.get(),i);uint64_t elements=1;for(int d=0;d<4;++d)elements*=ne[d];
                if(ne[0]%32||elements%32)throw std::runtime_error("block shape");
                for(uint64_t b=0;b<elements/32;b+=blocks_per_chunk){
                    const size_t n=std::min<uint64_t>(blocks_per_chunk,elements/32-b);
                    read_at(source,source_offset+b*34,raw.data(),n*34);dequant(raw.data(),fp32.data(),n*32);
                    ggml_fp32_to_fp16_row(fp32.data(),fp16.data(),n*32);target.write(reinterpret_cast<char*>(fp16.data()),n*32*2);
                }
            }else{
                const uint64_t bytes=gguf_get_tensor_size(input.get(),i);
                for(uint64_t b=0;b<bytes;b+=copied.size()){
                    const size_t n=std::min<uint64_t>(copied.size(),bytes-b);read_at(source,source_offset+b,copied.data(),n);target.write(reinterpret_cast<char*>(copied.data()),n);
                }
            }
            if(!target)throw std::runtime_error("payload write");
        }
        pad_to(target,642718016);target.close();if(!target||std::filesystem::file_size(dst)!=642718016)throw std::runtime_error("output size");
        gguf_ptr verify(gguf_init_from_file(argv[2],{true,nullptr}),gguf_free);
        if(!verify||gguf_get_n_tensors(verify.get())!=316||kv_bytes(verify.get())!=kv_bytes(input.get()))throw std::runtime_error("output header verification");
        std::ifstream derived(argv[2],std::ios::binary);std::vector<uint8_t>other(copied.size());uint64_t checked=0,unchanged_bytes=0;json tensors=json::array();
        for(int64_t i=0;i<316;++i){
            const std::string name=gguf_get_tensor_name(input.get(),i);
            if(name!=gguf_get_tensor_name(verify.get(),i))throw std::runtime_error("tensor order");
            const auto*before=gguf_get_tensor_ne(input.get(),i);const auto*after=gguf_get_tensor_ne(verify.get(),i);uint64_t elements=1;
            for(int d=0;d<4;++d){if(before[d]!=after[d])throw std::runtime_error("tensor shape changed");elements*=before[d];}
            const auto type=names.count(name)?GGML_TYPE_F16:gguf_get_tensor_type(input.get(),i);
            if(type!=gguf_get_tensor_type(verify.get(),i))throw std::runtime_error("output type");
            const uint64_t in_offset=src_data+gguf_get_tensor_offset(input.get(),i),out_offset=gguf_get_data_offset(verify.get())+gguf_get_tensor_offset(verify.get(),i);
            if(names.count(name)){
                // Independent scalar block decoding checks every exported FP16 value.
                for(uint64_t b=0;b<elements/32;b+=blocks_per_chunk){
                    const size_t n=std::min<uint64_t>(blocks_per_chunk,elements/32-b);
                    read_at(source,in_offset+b*34,raw.data(),n*34);read_at(derived,out_offset+b*64,fp16.data(),n*64);
                    for(size_t block=0;block<n;++block){ggml_fp16_t scale;std::memcpy(&scale,raw.data()+block*34,2);const float s=ggml_fp16_to_fp32(scale);
                        for(size_t k=0;k<32;++k){int8_t q;std::memcpy(&q,raw.data()+block*34+2+k,1);const auto reference=ggml_fp32_to_fp16(s*float(q));
                            if(!std::isfinite(ggml_fp16_to_fp32(reference))||std::memcmp(&reference,&fp16[block*32+k],2))throw std::runtime_error("scalar FP16 reconstruction mismatch/nonfinite");++checked;}
                    }
                }
            }else{
                const uint64_t bytes=gguf_get_tensor_size(input.get(),i);
                for(uint64_t b=0;b<bytes;b+=copied.size()){
                    const size_t n=std::min<uint64_t>(copied.size(),bytes-b);read_at(source,in_offset+b,copied.data(),n);read_at(derived,out_offset+b,other.data(),n);
                    if(std::memcmp(copied.data(),other.data(),n))throw std::runtime_error("unselected tensor changed");unchanged_bytes+=n;
                }
            }
            tensors.push_back({{"name",name},{"selected",bool(names.count(name))},{"elements",elements},{"output_offset",out_offset},{"output_type",ggml_type_name(type)}});
        }
        if(checked!=201326592)throw std::runtime_error("value coverage");
        std::ofstream receipt(argv[4]);receipt<<json{{"status","CPU_STREAMED_FFN_DERIVED_FILE_VERIFIED_NOT_GPU_TESTED"},{"output_bytes",642718016},
            {"selected_tensors",48},{"all_tensor_headers_checked",316},{"selected_values_scalar_checked",checked},{"unselected_bytes_bit_exact",unchanged_bytes},
            {"all_KV_metadata_bit_exact",true},{"chunk_quantized_blocks",blocks_per_chunk},{"tensors",tensors},
            {"model_calls",0},{"GPU_kernel_calls",0},{"FPGA_operations",0}}.dump(2)<<'\n';if(!receipt)throw std::runtime_error("receipt write");
        std::cout<<"VERIFIED48FFN/201326592FP16values;unselected tensors and KV metadata unchanged;0model calls"<<std::endl;return 0;
    }catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}
}
