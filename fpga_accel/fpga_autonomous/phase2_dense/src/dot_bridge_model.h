#pragma once
// C behavioral model for a source-controlled RTL replacement, not an HLS
// blackbox latency estimate. The build preserves raw HLS RTL and separately
// records the replacement and its verification. Only Vivado resources AFTER
// replacement can describe the hybrid implementation.
using PairWord=ap_uint<115>;
static ScalePair read_pair_word(PairWord word) {
#pragma HLS INLINE
    ScalePair p;p.dot[0]=word.range(20,0);p.dot[1]=word.range(41,21);p.dx=word.range(73,42);
    p.dw[0]=word.range(89,74);p.dw[1]=word.range(105,90);p.row=word.range(112,106);p.column_pair=word.range(114,113);return p;
}
static void make_contexts(ap_uint<256>xq[RG_MAX_M][KG],ap_uint<32>xs[RG_MAX_M][KG],
    hls::stream<WeightGroup>&weights,hls::stream<ap_uint<3335>>&out,
    unsigned m,unsigned n,unsigned chunks) {
#pragma HLS INLINE off
    for(unsigned n0=0;n0<n;n0+=TN)for(unsigned chunk=0;chunk<chunks;chunk++)for(unsigned group=0;group<4;group++) {
        WeightGroup tile=weights.read();
#pragma HLS ARRAY_PARTITION variable=tile.q complete
#pragma HLS ARRAY_PARTITION variable=tile.d complete
        for(unsigned m0=0;m0<m;m0+=TM) {
#pragma HLS PIPELINE II=1
            ap_uint<3335>c=0;
            for(unsigned mi=0;mi<4;mi++) {
#pragma HLS UNROLL
                c.range(mi*256+255,mi*256)=(m0+mi<m)?xq[m0+mi][chunk*4+group]:ap_uint<256>(0);
                c.range(3072+mi*32+31,3072+mi*32)=(m0+mi<m)?xs[m0+mi][chunk*4+group]:ap_uint<32>(0);
            }
            for(unsigned no=0;no<8;no++) {
#pragma HLS UNROLL
                c.range(1024+no*256+255,1024+no*256)=tile.q[no];
                c.range(3200+no*16+15,3200+no*16)=tile.d[no];
            }
            c.range(3334,3328)=m0;out.write(c);
        }
    }
}
static void packed_dot_bridge(hls::stream<ap_uint<3335>>&contexts,
    hls::stream<PairWord>&pairs,unsigned count) {
#pragma HLS INLINE off
    for(unsigned item=0;item<count;item++) {
        ap_uint<3335>c=contexts.read();
        for(unsigned mi=0;mi<4;mi++)for(unsigned np=0;np<4;np++) {
            int dot0=0,dot1=0;
            for(unsigned k=0;k<32;k++) {
                ap_int<8>x=c.range(mi*256+k*8+7,mi*256+k*8);
                ap_int<8>w0=c.range(1024+np*512+k*8+7,1024+np*512+k*8);
                ap_int<8>w1=c.range(1280+np*512+k*8+7,1280+np*512+k*8);
                dot0+=x.to_int()*w0.to_int();dot1+=x.to_int()*w1.to_int();
            }
            PairWord p=0;p.range(20,0)=ap_int<21>(dot0);p.range(41,21)=ap_int<21>(dot1);
            p.range(73,42)=c.range(3072+mi*32+31,3072+mi*32);
            p.range(89,74)=c.range(3200+np*32+15,3200+np*32);
            p.range(105,90)=c.range(3216+np*32+15,3216+np*32);
            p.range(112,106)=ap_uint<7>(c.range(3334,3328))+mi;p.range(114,113)=np;
            pairs.write(p);
        }
    }
}
