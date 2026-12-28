#pragma once
#include <ap_int.h>

//21bytes:FP16 scale(2),eight3-bit position codes(3),sixteenINT8(16).
int sparse24_dot(ap_uint<168> block, ap_uint<256> activation, ap_int<21> *dot);
