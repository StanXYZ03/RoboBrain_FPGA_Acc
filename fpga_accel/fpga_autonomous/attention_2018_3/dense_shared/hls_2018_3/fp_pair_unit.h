#pragma once
#include <ap_int.h>
#include <hls_stream.h>
// Independent arithmetic pipeline: no accumulator memory or DDR controller.
// Input: dx32,dw0/1x16,dot0/1x21,previous0/1x32,tag16 (186 low bits).
// Output: updated0/1x32,valid0/1,tag16 (82 low bits). Invalid lanes output0.
extern "C" void fp_pair_unit(hls::stream<ap_uint<256>>&input,hls::stream<ap_uint<128>>&output);
