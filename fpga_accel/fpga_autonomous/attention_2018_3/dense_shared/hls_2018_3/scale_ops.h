#pragma once
#include "fast_ops.h"
// Original model scales include FP16 subnormals. Normalize their exact integer
// significand before the SAME 24x11 DSP product; never flush or requantize them.
static CheckedFloat scale_mul_f32_f16(ap_uint<32>x,ap_uint<16>h) {
#pragma HLS INLINE
    ap_uint<8>ex=x.range(30,23);ap_uint<23>fx=x.range(22,0);
    ap_uint<5>eh=h.range(14,10);ap_uint<10>fh=h.range(9,0);
    bool sign=x[31]^h[15];CheckedFloat r;r.bits=0;r.valid=false;
    if(ex==255||eh==31||(ex==0&&fx!=0))return r;
    if((ex==0&&fx==0)||(eh==0&&fh==0)){r.bits[31]=sign;r.valid=true;return r;}
    ap_uint<24>mx=fx;mx[23]=1;ap_uint<11>mh=fh;ap_int<7>he=int(eh)-15;
    if(eh==0) {
        ap_uint<4>leading=0;
        for(unsigned bit=0;bit<10;bit++) {
#pragma HLS UNROLL
            if(fh[bit])leading=bit;
        }
        mh=ap_uint<11>(fh)<<(10-leading.to_uint());he=int(leading)-24;
    }else mh[10]=1;
    ap_uint<35>product=mx*mh;
#pragma HLS RESOURCE variable=product core=Mul latency=3
    bool high=product[34];
    ap_uint<24>mant=high?ap_uint<24>(product.range(34,11)):ap_uint<24>(product.range(33,10));
    bool guard=high?bool(product[10]):bool(product[9]);
    bool sticky=high?(product.range(9,0)!=0):(product.range(8,0)!=0);
    ap_int<11>e=int(ex)-127+int(he)+int(high);
    return checked_pack(mant,guard,sticky,e,sign);
}
