#pragma once
#include "ggml.h"
#include "json.hpp"
#include "mmq_request_policy.h"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace native_ffn {
using json=nlohmann::json;
using Clock=std::chrono::steady_clock;
inline void require(bool ok,const char *why){if(!ok)throw std::runtime_error(why);}
inline void sync(){require(cudaDeviceSynchronize()==cudaSuccess,"CUDA synchronize");}
inline double elapsed(Clock::time_point a,Clock::time_point b){return std::chrono::duration<double,std::milli>(b-a).count();}
inline void save(const std::string &path,const json &value){std::ofstream f(path);f<<value.dump(2)<<'\n';require(bool(f),"JSON write");}
inline json load(const std::string &path){std::ifstream f(path);require(bool(f),"JSON open");json value;f>>value;return value;}
template<class T>std::vector<T> read(const std::string &path){
    std::ifstream f(path,std::ios::binary|std::ios::ate);
    require(bool(f)&&f.tellg()>=0&&size_t(f.tellg())%sizeof(T)==0,"raw input extent");
    std::vector<T> values(size_t(f.tellg())/sizeof(T));f.seekg(0);
    f.read(reinterpret_cast<char*>(values.data()),values.size()*sizeof(T));require(bool(f),"raw input read");return values;
}
template<class T>void raw(const std::string &path,const std::vector<T>&v){
    std::ofstream f(path,std::ios::binary);f.write(reinterpret_cast<const char*>(v.data()),v.size()*sizeof(T));require(bool(f),"raw output write");
}
inline long freq(){long value=-1;std::ifstream f("/sys/class/devfreq/17000000.gv11b/cur_freq");f>>value;return value;}
inline bool route_enabled=false,tracing=false;
inline int64_t route_rows=0;
inline int forced=0;
struct launch{uintptr_t function;dim3 grid,block;size_t shared;int status;};
inline std::vector<launch> launches;
inline json launch_json(){
    json result=json::array();for(const auto&l:launches)result.push_back({{"function",l.function},
        {"grid",{l.grid.x,l.grid.y,l.grid.z}},{"block",{l.block.x,l.block.y,l.block.z}},
        {"shared_bytes",l.shared},{"status",l.status}});return result;
}
inline std::vector<int32_t> selected(int rows,int visual){
    require(rows>=68&&rows<=72&&visual>=0&&visual<=32,"selection extent");
    std::vector<int32_t> ids;for(int i=32;i<rows;++i)ids.push_back(i);
    std::vector<int> order={0,8,16,24};for(int i=0;i<32;++i)if(i%8)order.push_back(i);
    for(int i=0;i<visual;++i)ids.push_back(order[i]);return ids;
}
inline double relative(const std::vector<float>&a,const std::vector<float>&b){
    require(a.size()==b.size()&&!a.empty(),"comparison extent");double error=0,denom=0;
    for(size_t i=0;i<a.size();++i){require(std::isfinite(a[i])&&std::isfinite(b[i]),"nonfinite output");
        error+=std::pow(double(a[i])-b[i],2);denom+=double(b[i])*b[i];}return std::sqrt(error/std::max(denom,1e-30));
}
}
extern "C" bool native_real_mmq(ggml_type,int,int64_t,int64_t)asm("__real__Z24ggml_cuda_should_use_mmq9ggml_typeill");
extern "C" bool native_wrap_mmq(ggml_type,int,int64_t,int64_t)asm("__wrap__Z24ggml_cuda_should_use_mmq9ggml_typeill");
extern "C" bool native_wrap_mmq(ggml_type type,int cc,int64_t rows,int64_t experts){
    if(mmq_request_route::candidate(native_ffn::route_enabled,type,cc,rows,experts,native_ffn::route_rows)){
        ++native_ffn::forced;return true;
    }return native_real_mmq(type,cc,rows,experts);
}
extern "C" cudaError_t __real_cudaLaunchKernel(const void*,dim3,dim3,void**,size_t,cudaStream_t);
extern "C" cudaError_t __wrap_cudaLaunchKernel(const void*f,dim3 grid,dim3 block,void**args,size_t shared,cudaStream_t stream){
    auto status=__real_cudaLaunchKernel(f,grid,block,args,shared,stream);
    if(native_ffn::tracing)native_ffn::launches.push_back({reinterpret_cast<uintptr_t>(f),grid,block,shared,int(status)});
    return status;
}
