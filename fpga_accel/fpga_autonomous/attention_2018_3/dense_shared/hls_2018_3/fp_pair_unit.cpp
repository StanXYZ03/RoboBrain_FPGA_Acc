#include "fp_pair_unit.h"
#include "scale_ops.h"
union FPBits {unsigned u;float f;};
static float decode_fp(ap_uint<32>b){FPBits x;x.u=b.to_uint();return x.f;}
static ap_uint<32>encode_fp(float f){FPBits x;x.f=f;return x.u;}
extern "C" void fp_pair_unit(hls::stream<ap_uint<256>>&input,hls::stream<ap_uint<128>>&output) {
#pragma HLS INTERFACE ap_ctrl_none port=return
#pragma HLS INTERFACE ap_fifo port=input
#pragma HLS INTERFACE ap_fifo port=output
#pragma HLS PIPELINE II=1 enable_flush
    ap_uint<256>p=input.read();ap_uint<128>r=0;ap_uint<32>dx=p.range(31,0);
    for(unsigned lane=0;lane<2;lane++) {
#pragma HLS UNROLL
        ap_uint<16>dw=p.range(32+lane*16+15,32+lane*16);
        ap_int<21>dot=p.range(64+lane*21+20,64+lane*21);
        ap_uint<32>old=p.range(106+lane*32+31,106+lane*32);ap_uint<8>ae=old.range(30,23);
        CheckedFloat scale=scale_mul_f32_f16(dx,dw);ap_uint<8>se=scale.bits.range(30,23);
        bool valid=!dx[31]&&scale.valid&&((scale.bits.range(30,0)==0)||(se>=31&&se<=224))&&
                   ((old.range(30,0)==0)||(ae>=1&&ae<=252))&&dot>=-524288&&dot<=524288;
        float factor=decode_fp(valid?scale.bits:ap_uint<32>(0));float integer=float(dot);
        float delta=integer*factor;
#pragma HLS RESOURCE variable=delta core=FMul_meddsp latency=5
        float previous=decode_fp(valid?old:ap_uint<32>(0));float updated=previous+delta;
#ifdef FADD_DSP
#pragma HLS RESOURCE variable=updated core=FAddSub_fulldsp latency=9
#else
#pragma HLS RESOURCE variable=updated core=FAddSub_nodsp latency=9
#endif
        r.range(lane*32+31,lane*32)=valid?encode_fp(updated):ap_uint<32>(0);r[64+lane]=valid;
    }
    r.range(81,66)=p.range(185,170);output.write(r);
}
