#pragma once
// Behavioral reference ONLY. The actual RTL bridge reads a weight group once
// and reuses it for all M tiles, without copying W into an HLS context FIFO.
using PairWord=ap_uint<115>;
static ScalePair read_pair_word(PairWord word) {
#pragma HLS INLINE
    ScalePair p;p.dot[0]=word.range(20,0);p.dot[1]=word.range(41,21);p.dx=word.range(73,42);
    p.dw[0]=word.range(89,74);p.dw[1]=word.range(105,90);p.row=word.range(112,106);p.column_pair=word.range(114,113);return p;
}
static void load_reuse_weights(const ap_uint<256>*w,hls::stream<ap_uint<2176>>&out,unsigned n,unsigned chunks) {
#pragma HLS INLINE off
    unsigned offset=0;
    for(unsigned n0=0;n0<n;n0+=TN)for(unsigned g=0;g<chunks*4;g++) {
        ap_uint<2176> group=0;ap_uint<2048> q=0;
        for(unsigned no=0;no<TN;no++) {
#pragma HLS PIPELINE II=1
            q=(q>>256)|(ap_uint<2048>(w[offset++])<<1792);
        }
        group.range(2047,0)=q;
        ap_uint<256>scales=w[offset++];group.range(2175,2048)=scales.range(127,0);
        out.write(group);
    }
}
static void make_x_contexts(ap_uint<256>xq[RG_MAX_M][KG],ap_uint<32>xs[RG_MAX_M][KG],
    hls::stream<ap_uint<1159>>&out,unsigned m,unsigned n,unsigned chunks) {
#pragma HLS INLINE off
    for(unsigned n0=0;n0<n;n0+=TN)for(unsigned g=0;g<chunks*4;g++)for(unsigned m0=0;m0<m;m0+=TM) {
#pragma HLS PIPELINE II=1
        ap_uint<1159> c=0;
        for(unsigned mi=0;mi<TM;mi++) {
#pragma HLS UNROLL
            c.range(mi*256+255,mi*256)=(m0+mi<m)?xq[m0+mi][g]:ap_uint<256>(0);
            c.range(1024+mi*32+31,1024+mi*32)=(m0+mi<m)?xs[m0+mi][g]:ap_uint<32>(0);
        }
        c.range(1158,1152)=m0;out.write(c);
    }
}
static void reuse_dot_bridge(hls::stream<ap_uint<2176>>&weights,hls::stream<ap_uint<1159>>&contexts,
    hls::stream<PairWord>&pairs,unsigned count,unsigned mblocks) {
#pragma HLS INLINE off
    ap_uint<2176>w=0;unsigned block=0;
    for(unsigned item=0;item<count;item++) {
        if(block==0)w=weights.read();
        ap_uint<1159>x=contexts.read();
        for(unsigned mi=0;mi<TM;mi++)for(unsigned np=0;np<TN/2;np++) {
            int dot0=0,dot1=0;
            for(unsigned k=0;k<32;k++) {
                ap_int<8>q=x.range(mi*256+k*8+7,mi*256+k*8);
                ap_int<8>w0=w.range(np*512+k*8+7,np*512+k*8);
                ap_int<8>w1=w.range(256+np*512+k*8+7,256+np*512+k*8);
                dot0+=q.to_int()*w0.to_int();dot1+=q.to_int()*w1.to_int();
            }
            PairWord p=0;p.range(20,0)=ap_int<21>(dot0);p.range(41,21)=ap_int<21>(dot1);
            p.range(73,42)=x.range(1024+mi*32+31,1024+mi*32);
            p.range(89,74)=w.range(2048+np*32+15,2048+np*32);
            p.range(105,90)=w.range(2064+np*32+15,2064+np*32);
            p.range(112,106)=ap_uint<7>(x.range(1158,1152))+mi;p.range(114,113)=np;
            pairs.write(p);
        }
        if(block==mblocks-1)block=0;else block++;
    }
}
