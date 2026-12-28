#pragma once
#include <ap_int.h>
struct PwlResult {ap_uint<32>bits;bool valid;};
union PwlFloat {unsigned u;float f;};
static float pwl_decode(ap_uint<32>b){PwlFloat v;v.u=b.to_uint();return v.f;}
static ap_uint<32>pwl_encode(float f){PwlFloat v;v.f=f;return v.u;}
static ap_uint<32>half_rne(ap_uint<32>b) {
#pragma HLS INLINE
    ap_uint<8>e=b.range(30,23);ap_uint<32>r=b;
    if(e>1){r.range(30,23)=e-1;return r;}
    ap_uint<24>m=b.range(22,0);if(e==1)m[23]=1;
    ap_uint<24>rounded=(m>>1)+ap_uint<24>(m[0]&&m[1]);r.range(30,0)=rounded;return r;
}
template<int LANE>static PwlResult nonlinear_pwl(ap_uint<32>b,bool gelu) {
#pragma HLS INLINE
    // Each template instance has its own two-read ROM. Four lanes must not
    // contend for one two-port memory and silently lose the intended II.
    static const ap_uint<24>lut[2048]={
#include "nonlinear_pwl_values.inc"
    };
#pragma HLS BIND_STORAGE variable=lut type=rom_2p impl=bram
    PwlResult result;result.bits=0;result.valid=false;
    ap_uint<31>a=b.range(30,0);ap_uint<8>ex=b.range(30,23);bool negative=b[31];
    if(ex==255)return result;
    result.valid=true;
    if(ex<115){result.bits=half_rne(b);return result;}
    if(a>=0x41800000){result.bits=negative?ap_uint<32>(0x80000000u):ap_uint<32>(a);return result;}
    ap_uint<24>mant=b.range(22,0);mant[23]=1;
    // For2^-12<=|x|<16, Q18 is just a right shift of the FP significand.
    ap_uint<5>shift=132-ex;ap_uint<24>fixed=mant>>shift;
    ap_uint<10>index=fixed.range(21,12);ap_uint<12>fraction=fixed.range(11,0);
    ap_uint<11>address=(ap_uint<11>(gelu)<<10)|index;
    ap_uint<24>left=lut[address];ap_uint<24>right=(index==1023)?ap_uint<24>(gelu?0:30):lut[address+1];
    ap_int<19>difference=ap_int<25>(right)-ap_int<25>(left);
    ap_int<32>product=difference*ap_int<13>(fraction);
#pragma HLS BIND_OP variable=product op=mul impl=dsp latency=3
    ap_int<32>step=(product+2048)>>12;
    ap_uint<24>correction=ap_uint<24>(ap_int<32>(left)+step);
    ap_uint<32>cbits=0;
    if(correction!=0) {
        ap_uint<5>leading=0;
        for(unsigned bit=0;bit<24;bit++) {
#pragma HLS UNROLL
            if(correction[bit])leading=bit;
        }
        ap_uint<24>normalized=correction<<(23-leading.to_uint());
        cbits.range(30,23)=leading+103;cbits.range(22,0)=normalized.range(22,0);
    }
    if(negative){result.bits=cbits|0x80000000u;return result;}
    float updated=pwl_decode(ap_uint<32>(a))+pwl_decode(cbits|0x80000000u);
#pragma HLS BIND_OP variable=updated op=fadd impl=fabric latency=9
    result.bits=pwl_encode(updated);return result;
}
