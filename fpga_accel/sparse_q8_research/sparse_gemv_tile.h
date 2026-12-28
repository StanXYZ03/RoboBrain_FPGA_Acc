#pragma once
#include <ap_int.h>

// Both paths use the same pruned weights; only storage and dot implementation differ.
int sparse24_gemv_tile(const ap_uint<256> *weights, const ap_uint<256> *xq,
                       const ap_uint<16> *xs, float *y, int rows, int k_blocks);
int dense_q8_gemv_tile(const ap_uint<256> *weights, const ap_uint<256> *xq,
                      const ap_uint<16> *xs, float *y, int rows, int k_blocks);
