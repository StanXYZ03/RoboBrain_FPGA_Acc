#pragma once
#include "fast_ops.h"
// Candidate internal FIFO code only: no stored model format has changed.
// [16]=sign, [15:10]=E=unbiased_exponent+24, [9:0]=normalized fraction.
// E=63 encodes signed zero; E=62 preserves original Inf/NaN payload. All
// 65536 FP16 bit patterns round-trip exactly. The producer hoists this decode
// once per weight block instead of replicating it per activation/output pair.
static ap_uint<17> encode_half_scale(ap_uint<16>h) {
#pragma HLS INLINE
    ap_uint<5>e=h.range(14,10);ap_uint<10>f=h.range(9,0);ap_uint<17>code=0;code[16]=h[15];
    if(e==31){code.range(15,10)=62;code.range(9,0)=f;}
    else if(e!=0){code.range(15,10)=ap_uint<6>(e)+9;code.range(9,0)=f;}
    else if(f==0)code.range(15,10)=63;
    else {
        ap_uint<4>leading=0;
        for(unsigned b=0;b<10;b++) {
#pragma HLS UNROLL
            if(f[b])leading=b;
        }
        ap_uint<11>normalized=ap_uint<11>(f)<<(10-leading.to_uint());
        code.range(15,10)=leading;code.range(9,0)=normalized.range(9,0);
    }
    return code;
}
static CheckedFloat mul_f32_normalized_scale(ap_uint<32>x,ap_uint<17>h) {
#pragma HLS INLINE
    ap_uint<8>ex=x.range(30,23);ap_uint<23>fx=x.range(22,0);ap_uint<6>he=h.range(15,10);
    ap_uint<10>fh=h.range(9,0);bool sign=x[31]^h[16];CheckedFloat r;r.bits=0;r.valid=false;
    if(ex==255||(ex==0&&fx!=0)||(he>=40&&he!=63)||(he==63&&fh!=0))return r;
    if(ex==0||he==63){r.bits[31]=sign;r.valid=true;return r;}
    ap_uint<24>mx=fx;mx[23]=1;ap_uint<11>mh=fh;mh[10]=1;
    ap_uint<35>product=mx*mh;
#pragma HLS BIND_OP variable=product op=mul impl=dsp latency=3
    bool high=product[34];
    ap_uint<24>mant=high?ap_uint<24>(product.range(34,11)):ap_uint<24>(product.range(33,10));
    bool guard=high?bool(product[10]):bool(product[9]);
    bool sticky=high?(product.range(9,0)!=0):(product.range(8,0)!=0);
    ap_int<11>e=int(ex)-127+int(he)-24+int(high);
    return checked_pack(mant,guard,sticky,e,sign);
}
