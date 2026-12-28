void matrix_unpack(hls::stream<ap_uint<256>> &words,
                    hls::stream<ap_uint<168>> &records,int count) {
#pragma HLS INLINE off
    if(count<=0) return;
    const int beats=(count*21+31)/32;
    int consumed=1;
    ap_uint<256> first=words.read(),second=0;
    if(beats>1) {second=words.read();consumed=2;}
    ap_uint<5> offset=0;
    for(int index=0;index<count;++index) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=1 max=2957312
        const ap_uint<512> pair=(ap_uint<512>(second)<<256)|first;
        const ap_uint<8> shift=ap_uint<8>(offset)<<3;
        const ap_uint<512> aligned=pair>>shift;
        records.write(aligned.range(167,0));
        const ap_uint<6> next=ap_uint<6>(offset)+21;
        if(next>=32) {
            first=second;
            second=consumed<beats?words.read():ap_uint<256>(0);
            ++consumed;
        }
        offset=next;
    }
}
