#include "sparse_dot.h"

int sparse24_dot(ap_uint<168> block, ap_uint<256> activation, ap_int<21> *dot) {
#pragma HLS PIPELINE II=1
#pragma HLS INTERFACE ap_none port=block
#pragma HLS INTERFACE ap_none port=activation
#pragma HLS INTERFACE ap_vld port=dot
    ap_int<16> products[16];
    ap_int<17> sum8[8];
    ap_int<18> sum4[4];
    ap_int<19> sum2[2];
#pragma HLS ARRAY_PARTITION variable=products complete
#pragma HLS ARRAY_PARTITION variable=sum8 complete
#pragma HLS ARRAY_PARTITION variable=sum4 complete
#pragma HLS ARRAY_PARTITION variable=sum2 complete
    bool invalid = false;
    for (int group = 0; group < 8; ++group) {
#pragma HLS UNROLL
        ap_uint<3> code = block.range(16 + 3 * group + 2, 16 + 3 * group);
        ap_uint<2> p0 = 0, p1 = 0;
        switch (code.to_uint()) {
            case 0: p0=0; p1=1; break;
            case 1: p0=0; p1=2; break;
            case 2: p0=0; p1=3; break;
            case 3: p0=1; p1=2; break;
            case 4: p0=1; p1=3; break;
            case 5: p0=2; p1=3; break;
            default: invalid = true; break;
        }
        const ap_int<8> w0 = block.range(40 + 16 * group + 7, 40 + 16 * group);
        const ap_int<8> w1 = block.range(40 + 16 * group + 15, 40 + 16 * group + 8);
        ap_int<8> local[4];
#pragma HLS ARRAY_PARTITION variable=local complete
        for (int j = 0; j < 4; ++j) {
#pragma HLS UNROLL
            local[j] = activation.range(32 * group + 8 * j + 7, 32 * group + 8 * j);
        }
        const ap_int<8> x0 = local[p0.to_uint()];
        const ap_int<8> x1 = local[p1.to_uint()];
        products[2 * group] = w0 * x0;
        products[2 * group + 1] = w1 * x1;
    }
    for (int i = 0; i < 8; ++i) {
#pragma HLS UNROLL
        sum8[i] = ap_int<17>(products[2*i]) + ap_int<17>(products[2*i+1]);
    }
    for (int i = 0; i < 4; ++i) {
#pragma HLS UNROLL
        sum4[i] = ap_int<18>(sum8[2*i]) + ap_int<18>(sum8[2*i+1]);
    }
    for (int i = 0; i < 2; ++i) {
#pragma HLS UNROLL
        sum2[i] = ap_int<19>(sum4[2*i]) + ap_int<19>(sum4[2*i+1]);
    }
    const ap_int<21> total = ap_int<21>(sum2[0]) + ap_int<21>(sum2[1]);
    *dot = invalid ? ap_int<21>(0) : total;
    return invalid ? 1 : 0;
}
