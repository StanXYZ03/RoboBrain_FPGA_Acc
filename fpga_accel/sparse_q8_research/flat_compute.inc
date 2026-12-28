void matrix_compute(hls::stream<ap_uint<168>> &records,
                    const ap_uint<256> activation[max_blocks],
                    const float scales[max_blocks], float output[matrix_max_rows],
                    int rows, int k_blocks, int &error) {
#pragma HLS INLINE off
    bool invalid_code=false,invalid_scale=false;
    float ring[8]={};
#pragma HLS ARRAY_PARTITION variable=ring complete
    int row=0,block=0;
    const int count=rows*k_blocks;
    for(int index=0;index<count;++index) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=1 max=2957312
        const ap_uint<168> record=records.read();
        const ap_uint<16> scale_bits=record.range(15,0);
        const bool bad=scale_bits.range(14,10)==31;
        invalid_scale|=bad;
        const int dot=integer_dot<true>(record,activation[block],invalid_code);
        const float scale=(bad?0.0f:half_value(scale_bits))*scales[block];
        const float term=float(dot)*scale;
        const float previous=block<8?0.0f:ring[0];
        const float next=previous+term;
        for(int i=0;i<7;++i) {
#pragma HLS UNROLL
            ring[i]=ring[i+1];
        }
        ring[7]=next;
        if(block==k_blocks-1) {
            float final_ring[8];
#pragma HLS ARRAY_PARTITION variable=final_ring complete
            for(int i=0;i<8;++i) {
#pragma HLS UNROLL
                final_ring[i]=(k_blocks<8 && i<8-k_blocks)?0.0f:ring[i];
            }
            const float s0=final_ring[0]+final_ring[1],s1=final_ring[2]+final_ring[3];
            const float s2=final_ring[4]+final_ring[5],s3=final_ring[6]+final_ring[7];
            output[row]=(s0+s1)+(s2+s3);
            ++row;
            block=0;
        } else ++block;
    }
    error=invalid_code?2:(invalid_scale?3:0);
}
