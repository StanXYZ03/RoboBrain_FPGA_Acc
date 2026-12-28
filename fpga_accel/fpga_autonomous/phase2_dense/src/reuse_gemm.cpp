#include "resident_gemm.h"
#include "scale_ops.h"
#include <hls_stream.h>
constexpr unsigned TM=4,TN=8,KG=RG_MAX_K/32;
struct ScalePair {
    ap_int<21> dot[2];ap_uint<32> dx;ap_uint<16> dw[2];
    ap_uint<7> row;ap_uint<2> column_pair;
};
union F32Bits {unsigned u;float f;};
static float as_float(ap_uint<32> bits) {
#pragma HLS INLINE
    F32Bits v;v.u=bits.to_uint();return v.f;
}
static bool load_x(const ap_uint<128>*a,ap_uint<256>q[RG_MAX_M][KG],
                   ap_uint<32>d[RG_MAX_M][KG],unsigned m,unsigned chunks) {
#pragma HLS INLINE off
    bool error=false;unsigned chunk=0,row=0;ap_uint<4>part=0;ap_uint<128>lo=0;
    unsigned words=chunks*m*9;
    // A SINGLE contiguous AXI traversal; no separate scalar-scale request for
    // each 144-byte record. Only the on-chip bank destinations are decoded.
    activation_words:for(unsigned offset=0;offset<words;offset++) {
#pragma HLS PIPELINE II=1
        ap_uint<128>word=a[offset];
        if(part==0)for(unsigned g=0;g<4;g++) {
#pragma HLS UNROLL
            ap_uint<32> s=word.range(32*g+31,32*g);
            d[row][chunk*4+g]=s;
            if(s[31]||s.range(30,23)==255||(s.range(30,23)==0&&s.range(22,0)!=0))error=true;
        }
        else if(part[0])lo=word;
        else {
            ap_uint<256>joined;joined.range(127,0)=lo;joined.range(255,128)=word;
            q[row][chunk*4+(part.to_uint()/2-1)]=joined;
        }
        if(part==8){part=0;if(row==m-1){row=0;chunk++;}else row++;}else part++;
    }
    return error;
}
#include "reuse_bridge_model.h"
static void scale_consumer(hls::stream<PairWord>&input,float*out,
                           unsigned m,unsigned n,unsigned chunks,bool&error_out) {
#pragma HLS INLINE off
    float acc[2][RG_MAX_M][4];
#pragma HLS ARRAY_PARTITION variable=acc complete dim=1
#pragma HLS BIND_STORAGE variable=acc type=ram_2p impl=lutram
    bool error=false;
    for(unsigned n0=0;n0<n;n0+=TN) {
        unsigned nv=(n-n0<TN)?n-n0:TN;
        for(unsigned row=0;row<m;row++)for(unsigned pair=0;pair<4;pair++) {
#pragma HLS PIPELINE II=1
            acc[0][row][pair]=0;acc[1][row][pair]=0;
        }
        unsigned count=chunks*4*((m+3)/4)*16;
        scaling:for(unsigned item=0;item<count;item++) {
#pragma HLS PIPELINE II=1
// Producer emits each (row,column) once per 16 or more packets. The floating
// recurrence latency is <= 12; no adjacent-address recurrence is possible.
#pragma HLS DEPENDENCE variable=acc inter false
            ScalePair p=read_pair_word(input.read());
            for(unsigned lane=0;lane<2;lane++) {
#pragma HLS UNROLL
                CheckedFloat scale=scale_mul_f32_f16(p.dx,p.dw[lane]);
                ap_uint<8> exponent=scale.bits.range(30,23);
                bool domain=scale.valid&&((scale.bits.range(30,0)==0)||(exponent>=31&&exponent<=224));
                bool active=p.row<m && (unsigned(p.column_pair)*2+lane)<nv;
                if(active&&!domain)error=true;
                float factor=as_float(domain?scale.bits:ap_uint<32>(0));
                float integer=float(p.dot[lane]);
                float delta=integer*factor;
#pragma HLS BIND_OP variable=delta op=fmul impl=maxdsp latency=5
                if(active) {
                    float updated=acc[lane][p.row][p.column_pair]+delta;
#pragma HLS BIND_OP variable=updated op=fadd impl=fabric latency=8
                    acc[lane][p.row][p.column_pair]=updated;
                }
            }
        }
        for(unsigned row=0;row<m;row++)for(unsigned no=0;no<nv;no++) {
#pragma HLS PIPELINE II=1
            out[row*n+n0+no]=acc[no%2][row][no/2];
        }
    }
    error_out=error;
}
static void execute(ap_uint<256>xq[RG_MAX_M][KG],ap_uint<32>xs[RG_MAX_M][KG],
    const ap_uint<256>*weights,float*out,unsigned m,unsigned n,unsigned chunks,unsigned context_count,bool&error) {
#pragma HLS INLINE off
#pragma HLS DATAFLOW
    hls::stream<ap_uint<2176>>weights_stream("reused_weights");
    hls::stream<ap_uint<1159>>contexts("x_contexts");hls::stream<PairWord>pairs("scaled_dots");
#pragma HLS STREAM variable=weights_stream depth=2
#pragma HLS STREAM variable=contexts depth=2
#pragma HLS STREAM variable=pairs depth=32
#pragma HLS BIND_STORAGE variable=weights_stream type=fifo impl=lutram
#pragma HLS BIND_STORAGE variable=contexts type=fifo impl=lutram
#pragma HLS BIND_STORAGE variable=pairs type=fifo impl=lutram
    load_reuse_weights(weights,weights_stream,n,chunks);
    make_x_contexts(xq,xs,contexts,m,n,chunks);
    reuse_dot_bridge(weights_stream,contexts,pairs,context_count,(m+3)/4);
    scale_consumer(pairs,out,m,n,chunks,error);
}
extern "C" unsigned resident_gemm(const ap_uint<128>*activation,const ap_uint<256>*weights,
    float*output,unsigned m,unsigned n,unsigned k,
    unsigned long long&activation_bytes,unsigned long long&weight_bytes) {
#pragma HLS INTERFACE m_axi port=activation offset=slave bundle=xmem depth=65664 max_read_burst_length=64 num_read_outstanding=8
#pragma HLS INTERFACE m_axi port=weights offset=slave bundle=wmem depth=43776 max_read_burst_length=64 num_read_outstanding=8
#pragma HLS INTERFACE m_axi port=output offset=slave bundle=ymem depth=12288 max_write_burst_length=64
#pragma HLS INTERFACE s_axilite port=activation bundle=control
#pragma HLS INTERFACE s_axilite port=weights bundle=control
#pragma HLS INTERFACE s_axilite port=output bundle=control
#pragma HLS INTERFACE s_axilite port=m bundle=control
#pragma HLS INTERFACE s_axilite port=n bundle=control
#pragma HLS INTERFACE s_axilite port=k bundle=control
#pragma HLS INTERFACE s_axilite port=activation_bytes bundle=control
#pragma HLS INTERFACE s_axilite port=weight_bytes bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control
    activation_bytes=0;weight_bytes=0;
    if(!m||m>RG_MAX_M||!n||n>RG_MAX_N||!k||k>RG_MAX_K||k%128)return 1;
    ap_uint<256>xq[RG_MAX_M][KG];ap_uint<32>xs[RG_MAX_M][KG];
#pragma HLS ARRAY_PARTITION variable=xq cyclic factor=4 dim=1
#pragma HLS ARRAY_PARTITION variable=xs cyclic factor=4 dim=1
#pragma HLS ARRAY_PARTITION variable=xs cyclic factor=4 dim=2
#pragma HLS BIND_STORAGE variable=xq type=ram_2p impl=bram
#pragma HLS BIND_STORAGE variable=xs type=ram_2p impl=bram
    unsigned chunks=k/128;
    bool bad_x=load_x(activation,xq,xs,m,chunks);
    activation_bytes=(unsigned long long)m*chunks*144;
    if(bad_x)return 2;
    unsigned long long bytes=(unsigned long long)((n+7)/8)*chunks*4*288;
    unsigned context_count=((n+7)/8)*chunks*4*((m+3)/4);
    bool bad_scale=false;execute(xq,xs,weights,output,m,n,chunks,context_count,bad_scale);
    weight_bytes=bytes;
    // Status 2 invalidates the entire output buffer; no silent approximation.
    return bad_scale?2:0;
}
