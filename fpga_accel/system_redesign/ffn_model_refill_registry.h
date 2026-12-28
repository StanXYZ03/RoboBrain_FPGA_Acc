#pragma once
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ffn_model_refill {
enum policy {full=0,base4=1,refill=2,protected_refill=3};
struct route {ggml_tensor *get=nullptr,*set=nullptr,*zero=nullptr,*slope=nullptr,*bias=nullptr;int kept=0;};
inline policy current=full;
inline ggml_context *coeff_ctx=nullptr;
inline ggml_backend_t coeff_backend=nullptr;
inline ggml_backend_buffer_t coeff_buffer=nullptr;
inline std::array<std::array<ggml_tensor*,2>,32> coefficients{};
inline std::map<std::pair<int,int>,route> routes;
inline bool approximated(int layer,policy mode){return mode!=full&&layer>=3&&layer<=34&&
    !(mode==protected_refill&&layer>=11&&layer<=18);}
inline int count(int rows,policy mode){return mode==base4||rows==68?4:80-rows;}
inline std::vector<int32_t> indices(int rows,int kept){
    std::vector<int32_t> ids;for(int i=32;i<rows;++i)ids.push_back(i);
    std::vector<int> order={0,8,16,24};for(int i=0;i<32;++i)if(i%8)order.push_back(i);
    for(int i=0;i<kept;++i)ids.push_back(order[i]);return ids;
}
inline void check(bool ok,const char*why){if(!ok)throw std::runtime_error(why);}
inline void initialize(const char*filename){
    check(!coeff_ctx&&!coeff_buffer&&routes.empty(),"auxiliary registry already initialized");
    std::ifstream f(filename,std::ios::binary|std::ios::ate);
    check(bool(f)&&f.tellg()==std::streamoff(32*2*2560*4),"fixed affine binary extent");
    std::vector<float> values(32*2*2560);f.seekg(0);f.read(reinterpret_cast<char*>(values.data()),values.size()*4);
    check(bool(f),"affine read");for(float x:values)check(std::isfinite(x),"nonfinite affine parameter");
    coeff_ctx=ggml_init({2<<20,nullptr,true});check(coeff_ctx,"auxiliary metadata");
    for(int l=0;l<32;++l)for(int j=0;j<2;++j)coefficients[l][j]=ggml_new_tensor_1d(coeff_ctx,GGML_TYPE_F32,2560);
    for(int rows=68;rows<=72;++rows){
        auto*zero=ggml_new_tensor_2d(coeff_ctx,GGML_TYPE_F32,2560,rows-32);
        for(int mode=1;mode<=3;++mode){
            const int k=count(rows,policy(mode)),m=rows-32+k;
            routes[{rows,mode}]={ggml_new_tensor_1d(coeff_ctx,GGML_TYPE_I32,m),
                ggml_new_tensor_1d(coeff_ctx,GGML_TYPE_I64,m),zero,nullptr,nullptr,k};
        }
    }
    coeff_backend=ggml_backend_cuda_init(0);check(coeff_backend,"auxiliary CUDA backend");
    coeff_buffer=ggml_backend_alloc_ctx_tensors(coeff_ctx,coeff_backend);check(coeff_buffer,"auxiliary buffer");
    ggml_backend_buffer_set_usage(coeff_buffer,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for(int l=0;l<32;++l)for(int j=0;j<2;++j)
        ggml_backend_tensor_set(coefficients[l][j],values.data()+(l*2+j)*2560,0,2560*4);
    for(auto&item:routes){
        auto&r=item.second;const int rows=item.first.first;auto ids=indices(rows,r.kept);
        std::vector<int64_t> wide(ids.begin(),ids.end());std::vector<float> zeros((rows-32)*2560,0);
        ggml_backend_tensor_set(r.get,ids.data(),0,ids.size()*4);ggml_backend_tensor_set(r.set,wide.data(),0,wide.size()*8);
        ggml_backend_tensor_set(r.zero,zeros.data(),0,zeros.size()*4);
    }
    ggml_backend_synchronize(coeff_backend);
}
inline route plan(int64_t rows,int layer){
    if(!approximated(layer,current)||rows<68||rows>72)return {};
    check(coeff_buffer&&layer>=3&&layer<=34,"missing frozen affine registry");
    auto value=routes.at({int(rows),int(current)});
    value.slope=coefficients[layer-3][0];value.bias=coefficients[layer-3][1];return value;
}
inline void release(){
    routes.clear();if(coeff_buffer)ggml_backend_buffer_free(coeff_buffer);if(coeff_ctx)ggml_free(coeff_ctx);
    if(coeff_backend)ggml_backend_free(coeff_backend);coeff_buffer=nullptr;coeff_ctx=nullptr;coeff_backend=nullptr;current=full;
}
}
