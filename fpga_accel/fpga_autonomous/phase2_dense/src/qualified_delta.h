#pragma once
#include "scale_ops.h"
// Exact RNE factor*INT21 for the matrix's QUALIFIED factor exponent31..224,
// |n|<=524288. n is exactly representable in FP32, so this equals the native
// FP32(float(n)*factor) operation. It does not change accumulation order.
// Normalize a 44-bit exact product LEFT to a fixed binary point; guard and
// sticky are fixed slices, avoiding a general floating multiplier/converter.
static CheckedFloat qualified_delta(ap_uint<32>x,ap_int<21>n) {
#pragma HLS INLINE
    CheckedFloat r;r.bits=0;r.valid=false;
    bool negative=n[20],sign=x[31]^negative;ap_int<22>wide=n;
    ap_uint<21>mag=negative?ap_uint<21>(-wide):ap_uint<21>(wide);
    ap_uint<8>ex=x.range(30,23);ap_uint<23>frac=x.range(22,0);
    if(mag>524288)return r;
    if((ex==0&&frac==0)||mag==0) {
        // A nonfinite factor is never accepted even when n==0.
        if(!((ex==0&&frac==0)||(ex>=31&&ex<=224)))return r;
        r.bits[31]=sign;r.valid=true;return r;
    }
    if(ex<31||ex>224)return r;
    ap_uint<24>mx=frac;mx[23]=1;
    ap_uint<17>lo=mag.range(16,0);ap_uint<3>hi=mag.range(19,17);
    ap_uint<41>low_product=mx*lo;
#pragma HLS BIND_OP variable=low_product op=mul impl=dsp latency=3
    ap_uint<27>high_product=mx*hi;
#pragma HLS BIND_OP variable=high_product op=mul impl=fabric latency=2
    ap_uint<44>product=ap_uint<44>(low_product)+(ap_uint<44>(high_product)<<17);
    ap_uint<5>leading=0;
    for(unsigned bit=0;bit<20;bit++) {
#pragma HLS UNROLL
        if(mag[bit])leading=bit;
    }
    ap_uint<6>probe=24+leading;bool high=product[probe];
    ap_uint<5>shift=leading+ap_uint<1>(high),left=20-shift;
    ap_uint<44>normalized=product<<left;
    ap_uint<24>mant=normalized.range(43,20);
    bool guard=normalized[19],sticky=normalized.range(18,0)!=0;
    ap_uint<25>rounded=ap_uint<25>(mant)+ap_uint<1>(guard&&(sticky||mant[0]));
    ap_uint<9>new_ex=ap_uint<9>(ex)+shift+ap_uint<1>(rounded[24]);
    r.bits.range(22,0)=rounded.range(22,0);r.bits.range(30,23)=new_ex.range(7,0);r.bits[31]=sign;
    r.valid=true;return r;
}
