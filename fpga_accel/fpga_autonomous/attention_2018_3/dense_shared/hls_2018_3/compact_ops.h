#pragma once
#include <ap_int.h>

struct PairProducts { ap_int<16> a,b; };

// Two signed INT8 products with one common input, exact carry correction.
// No packed accumulation: the low 16-bit product is extracted before summing.
static PairProducts packed_i8(ap_int<8> x,ap_int<8> w0,ap_int<8> w1) {
#pragma HLS INLINE
    ap_int<27> packed=ap_int<27>(w0)+(ap_int<27>(w1)<<16);
    ap_int<35> product=packed*x;
#pragma HLS RESOURCE variable=product core=Mul latency=3
    ap_int<16> low=product.range(15,0);
    ap_int<19> high=product>>16;
    if(low<0)high+=1;
    PairProducts y; y.a=low;y.b=high;return y;
}

template<int W> static ap_uint<32> round_binary32(ap_uint<W> p,ap_int<12> power,bool sign) {
#pragma HLS INLINE
    ap_uint<32> out=0;out[31]=sign;
    if(p==0)return out;
    int high=0;
    leading:for(int bit=0;bit<W;bit++) {
#pragma HLS UNROLL
        if(p[bit])high=bit;
    }
    int exponent=power.to_int()+high;
    if(exponent>127){out.range(30,0)=0x7f800000;return out;}
    bool normal=exponent>=-126;
    int shift=normal?high-23:-149-power.to_int();
    ap_uint<W+1> rounded=0,wide=p;
    if(shift<=0)rounded=wide<<(-shift);
    else if(shift<=W) {
        rounded=wide>>shift;
        ap_uint<W+1> remainder=wide-(rounded<<shift);
        ap_uint<W+1> midpoint=ap_uint<W+1>(1)<<(shift-1);
        if(remainder>midpoint || (remainder==midpoint && rounded[0]))rounded+=1;
    }
    if(normal) {
        if(rounded[24]){rounded>>=1;exponent++;}
        if(exponent>127){out.range(30,0)=0x7f800000;return out;}
        out.range(30,23)=exponent+127;out.range(22,0)=rounded.range(22,0);
    } else {
        // Rounding the largest subnormal to the smallest normal is automatic.
        out.range(30,0)=rounded;
    }
    return out;
}

// Exact IEEE-RNE FP32 * FP16 -> FP32 for finite values, including subnormals.
// NaNs are canonicalized (payload propagation is not part of this contract).
static ap_uint<32> mul_f32_f16(ap_uint<32> x,ap_uint<16> h) {
#pragma HLS INLINE
    bool sign=x[31]^h[15];
    ap_uint<8> ex=x.range(30,23);ap_uint<23> fx=x.range(22,0);
    ap_uint<5> eh=h.range(14,10);ap_uint<10> fh=h.range(9,0);
    bool zx=(ex==0 && fx==0),zh=(eh==0 && fh==0);
    if((ex==255 && fx!=0)||(eh==31 && fh!=0)||((ex==255)&&zh)||((eh==31)&&zx))return 0x7fc00000;
    if(ex==255||eh==31)return (ap_uint<32>(sign)<<31)|ap_uint<32>(0x7f800000);
    if(zx||zh)return ap_uint<32>(sign)<<31;
    ap_uint<24> mx=fx;if(ex!=0)mx[23]=1;
    ap_uint<11> mh=fh;if(eh!=0)mh[10]=1;
    ap_int<12> px=(ex==0)?-149:int(ex)-150;
    ap_int<12> ph=(eh==0)?-24:int(eh)-25;
    ap_uint<35> product=mx*mh;
#pragma HLS RESOURCE variable=product core=Mul latency=3
    return round_binary32<35>(product,ap_int<12>(px+ph),sign);
}

// Exact FP32 * signed INT21 -> FP32. The upper four integer bits use fabric;
// the 24x17 lower significand product fits one DSP48E2, no FP32 multiplier IP.
static ap_uint<32> mul_f32_i21(ap_uint<32> x,ap_int<21> integer) {
#pragma HLS INLINE
    bool neg=integer<0,sign=x[31]^neg;
    ap_uint<8> ex=x.range(30,23);ap_uint<23> fx=x.range(22,0);
    if((ex==255 && fx!=0)||(ex==255 && integer==0))return 0x7fc00000;
    if(ex==255)return (ap_uint<32>(sign)<<31)|ap_uint<32>(0x7f800000);
    if(integer==0 || (ex==0 && fx==0))return ap_uint<32>(sign)<<31;
    ap_int<22> extended=integer;
    ap_uint<21> magnitude=neg?ap_uint<21>(-extended):ap_uint<21>(extended);
    ap_uint<24> mx=fx;if(ex!=0)mx[23]=1;
    ap_uint<17> lo=magnitude.range(16,0);ap_uint<4> hi=magnitude.range(20,17);
    ap_uint<41> low_product=mx*lo;
#pragma HLS RESOURCE variable=low_product core=Mul latency=3
    ap_uint<28> high_product=mx*hi;
#pragma HLS RESOURCE variable=high_product core=Mul_LUT latency=2
    ap_uint<45> product=ap_uint<45>(low_product)+(ap_uint<45>(high_product)<<17);
    ap_int<12> px=(ex==0)?-149:int(ex)-150;
    return round_binary32<45>(product,px,sign);
}

extern "C" unsigned compact_batch(const ap_uint<128>* input,ap_uint<128>* output,unsigned n);
