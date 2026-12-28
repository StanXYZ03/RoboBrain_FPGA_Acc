#include "fast_ops.h"
extern "C" unsigned fast_batch(const ap_uint<128>*input,ap_uint<128>*output,unsigned n){
#pragma HLS INTERFACE m_axi port=input offset=slave bundle=source depth=4096 max_read_burst_length=16 num_read_outstanding=4
#pragma HLS INTERFACE m_axi port=output offset=slave bundle=result depth=4096 max_write_burst_length=16
#pragma HLS INTERFACE s_axilite port=input bundle=control
#pragma HLS INTERFACE s_axilite port=output bundle=control
#pragma HLS INTERFACE s_axilite port=n bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control
    if(!n||n>4096)return 1;
    ops:for(unsigned j=0;j<n;j++){
#pragma HLS PIPELINE II=1
        ap_uint<128>v=input[j],y=0;ap_uint<32>x=v.range(31,0);ap_uint<16>h=v.range(47,32);
        ap_int<21>i=v.range(68,48);ap_int<8>a=v.range(76,69),b=v.range(84,77),c=v.range(92,85);
        CheckedFloat hf=normal_mul_f32_f16(x,h),fi=normal_mul_f32_i21(x,i);
        PairProducts p=packed_i8(a,b,c);y.range(31,0)=hf.bits;y.range(63,32)=fi.bits;
        y.range(79,64)=p.a;y.range(95,80)=p.b;y[96]=hf.valid;y[97]=fi.valid;output[j]=y;
    }
    return 0;
}
