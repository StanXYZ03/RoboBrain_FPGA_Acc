#pragma once
// NEW numeric candidate: exact rational127*x/amax, ties away from zero.
// It is NOT claimed byte-identical to CUDA's rounded/approximate reciprocal.
#include <ap_int.h>
struct D4Scale {ap_uint<32>bits;bool valid;};
struct D4Quant {ap_int<8>q;bool valid;};
static D4Scale d4_scale_exact(ap_uint<32>amax) {
#pragma HLS INLINE
    D4Scale r;r.bits=0;r.valid=false;
    ap_uint<8>ex=amax.range(30,23);ap_uint<23>frac=amax.range(22,0);
    if(amax[31]||ex==255)return r;
    if(amax==0){r.valid=true;return r;}
    if(ex==0)return r;
    ap_uint<24>m=frac;m[23]=1;bool high=m>=16646144;
    ap_int<10>e=ap_int<10>(ex)-7+int(high);
    // The compute core's D4 input requires normal scales or+0. Do not flush.
    if(e<=0||e>=255)return r;
    ap_uint<31>numerator=ap_uint<31>(m)<<(high?6:7);
    ap_uint<24>mant=numerator/127;ap_uint<7>rem=numerator%127;
    if(rem>=64)mant=mant+1;
    r.bits.range(30,23)=ap_uint<8>(e);r.bits.range(22,0)=mant.range(22,0);r.valid=true;return r;
}
static D4Quant d4_quant_exact(ap_uint<32>x,ap_uint<32>amax) {
#pragma HLS INLINE
    D4Quant r;r.q=0;r.valid=false;
    ap_uint<31>mag=x.range(30,0);ap_uint<8>xe=x.range(30,23),me=amax.range(30,23);
    D4Scale scale=d4_scale_exact(amax);
    if(!scale.valid||xe==255||mag>amax)return r;
    r.valid=true;if(mag==0||amax==0)return r;
    ap_uint<9>effective=(xe==0)?ap_uint<9>(1):ap_uint<9>(xe);
    ap_uint<9>delta=ap_uint<9>(me)-effective;
    if(delta>=9)return r;
    ap_uint<24>mx=x.range(22,0),mm=amax.range(22,0);if(xe!=0)mx[23]=1;mm[23]=1;
    ap_uint<31>numerator=(ap_uint<31>(mx)<<7)-mx;
    ap_uint<32>denominator=ap_uint<32>(mm)<<delta.to_uint();
    ap_uint<32>remainder=numerator;ap_uint<8>quotient=0;
    for(int bit=6;bit>=0;bit--) {
#pragma HLS UNROLL
        ap_uint<39>trial=ap_uint<39>(denominator)<<bit;
        if(ap_uint<39>(remainder)>=trial){remainder=remainder-ap_uint<32>(trial);quotient[bit]=1;}
    }
    if((ap_uint<33>(remainder)<<1)>=denominator)quotient=quotient+1;
    ap_int<9>signed_q=ap_int<9>(quotient);if(x[31])signed_q=-signed_q;r.q=signed_q;return r;
}
