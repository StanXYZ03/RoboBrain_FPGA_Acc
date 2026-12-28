#pragma once
#include <ap_int.h>

int sparse24_gemv_matrix(const ap_uint<256> *weights, const ap_uint<256> *xq,
                         const ap_uint<16> *xs, float *y, int rows, int k_blocks);
