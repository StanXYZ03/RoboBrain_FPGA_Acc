#include "mmq_route_runtime.h"
#include <atomic>
#include <mutex>
#include <stdexcept>

namespace {
std::atomic<bool> active{false};
bool enabled=false,overflow=false;
std::mutex gate;
std::vector<mmq_route::decision> records;
}
extern "C" bool original_mmq(ggml_type,int,int64_t,int64_t) asm("__real__Z24ggml_cuda_should_use_mmq9ggml_typeill");
extern "C" bool selected_mmq(ggml_type,int,int64_t,int64_t) asm("__wrap__Z24ggml_cuda_should_use_mmq9ggml_typeill");
extern "C" bool selected_mmq(ggml_type type,int cc,int64_t rows,int64_t experts) {
    if(!active.load(std::memory_order_acquire)) return original_mmq(type,cc,rows,experts);
    std::lock_guard<std::mutex> lock(gate);
    const bool forced=mmq_route::candidate(enabled,type,cc,rows,experts);
    const bool selected=forced || original_mmq(type,cc,rows,experts);
    if(records.size()==1024) overflow=true;
    else records.push_back({type,cc,rows,experts,forced,!forced,selected});
    return selected;
}
void mmq_route::begin(bool enable_candidate) {
    std::lock_guard<std::mutex> lock(gate);
    if(active.load()) throw std::runtime_error("route recording already active");
    records.clear();records.reserve(1024);overflow=false;enabled=enable_candidate;
    active.store(true,std::memory_order_release);
}
std::vector<mmq_route::decision> mmq_route::finish() {
    std::lock_guard<std::mutex> lock(gate);
    if(!active.exchange(false)) throw std::runtime_error("route recording inactive");
    enabled=false;
    if(overflow) throw std::runtime_error("route recording overflow; invalid trace");
    return records;
}
