#pragma once
#include "compact_ops.h"
struct CheckedFloat { ap_uint<32> bits; bool valid; };

// This is an exact, explicitly guarded domain, NOT reduced mantissa precision.
// Nonzero inputs and outputs must be normal. Zero inputs are supported.
// Unsupported subnormal/overflow/NaN/Inf inputs are rejected for caller fallback.
static CheckedFloat checked_pack(ap_uint<24> mantissa,bool guard,bool sticky,ap_int<11> exponent,bool sign) {
#pragma HLS INLINE
    ap_uint<25> rounded=mantissa;
    if(guard && (sticky||mantissa[0]))rounded+=1;
    if(rounded[24]){rounded>>=1;exponent+=1;}
    CheckedFloat result;result.bits=0;result.valid=false;
    if(exponent < -126 || exponent>127)return result;
    result.bits[31]=sign;result.bits.range(30,23)=exponent+127;result.bits.range(22,0)=rounded.range(22,0);result.valid=true;
    return result;
}
static CheckedFloat normal_mul_f32_f16(ap_uint<32> x,ap_uint<16> h) {
#pragma HLS INLINE
    ap_uint<8> ex=x.range(30,23);ap_uint<23> fx=x.range(22,0);
    ap_uint<5> eh=h.range(14,10);ap_uint<10> fh=h.range(9,0);
    bool sign=x[31]^h[15];CheckedFloat result;result.bits=0;result.valid=false;
    if(ex==255 || eh==31 || (ex==0&&fx!=0)||(eh==0&&fh!=0))return result;
    if((ex==0&&fx==0)||(eh==0&&fh==0)){result.bits[31]=sign;result.valid=true;return result;}
    ap_uint<24> mx=fx;mx[23]=1;ap_uint<11> mh=fh;mh[10]=1;
    ap_uint<35> product=mx*mh;
#pragma HLS RESOURCE variable=product core=Mul latency=3
    bool high=product[34];
    ap_uint<24> mant=high?ap_uint<24>(product.range(34,11)):ap_uint<24>(product.range(33,10));
    bool guard=high?bool(product[10]):bool(product[9]);
    bool sticky=high?(product.range(9,0)!=0):(product.range(8,0)!=0);
    ap_int<11> e=int(ex)-127+int(eh)-15+int(high);
    return checked_pack(mant,guard,sticky,e,sign);
}
static CheckedFloat normal_mul_f32_i21(ap_uint<32> x,ap_int<21> integer) {
#pragma HLS INLINE
    ap_uint<8> ex=x.range(30,23);ap_uint<23> fx=x.range(22,0);bool neg=integer<0,sign=x[31]^neg;
    CheckedFloat result;result.bits=0;result.valid=false;
    if(ex==255||(ex==0&&fx!=0))return result;
    if(integer==0 || ex==0){result.bits[31]=sign;result.valid=true;return result;}
    ap_int<22> extended=integer;
    ap_uint<21> magnitude=neg?ap_uint<21>(-extended):ap_uint<21>(extended);
    ap_uint<5> high=0;
    integer_leading:for(int bit=0;bit<21;bit++) {
#pragma HLS UNROLL
        if(magnitude[bit])high=bit;
    }
    ap_uint<24> mx=fx;mx[23]=1;
    ap_uint<17> lo=magnitude.range(16,0);ap_uint<4> hi=magnitude.range(20,17);
    ap_uint<41> low_product=mx*lo;
#pragma HLS RESOURCE variable=low_product core=Mul latency=3
    ap_uint<28> high_product=mx*hi;
#pragma HLS RESOURCE variable=high_product core=Mul_LUT latency=2
    ap_uint<45> product=ap_uint<45>(low_product)+(ap_uint<45>(high_product)<<17);
    ap_uint<5> shift=high;
    ap_uint<6> candidate_bit=ap_uint<6>(high)+24;
    if(product[candidate_bit.to_uint()])shift+=1;
    ap_uint<24> mant=product>>shift.to_uint();
    bool guard=false,sticky=false;
    if(shift!=0){
        guard=product[shift.to_uint()-1];
        ap_uint<22> lower=product.range(21,0);
        ap_uint<22> mask=(ap_uint<22>(1)<<(shift.to_uint()-1))-1;
        sticky=(lower&mask)!=0;
    }
    ap_int<11> exponent=int(ex)-127+int(shift);
    return checked_pack(mant,guard,sticky,exponent,sign);
}
extern "C" unsigned fast_batch(const ap_uint<128>*input,ap_uint<128>*output,unsigned n);
