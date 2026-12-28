#pragma once
#include <ap_int.h>
// Prototype geometry is deliberately bounded. No model runtime is changed.
constexpr unsigned RG_MAX_M=96, RG_MAX_N=128, RG_MAX_K=9728;
extern "C" unsigned resident_gemm(const ap_uint<128>* activation,
    const ap_uint<256>* weights, float* output,
    unsigned m,unsigned n,unsigned k,
    unsigned long long& activation_bytes,unsigned long long& weight_bytes);
