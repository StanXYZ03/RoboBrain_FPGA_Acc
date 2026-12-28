// One translation unit reuses the frozen r4 arithmetic without changing that kernel.
#include "sparse_gemv_tile.cpp"
#include "sparse_gemv_matrix.h"

namespace {
constexpr int matrix_max_rows=9728;

void matrix_load_words(const ap_uint<256> *memory,
                       hls::stream<ap_uint<256>> &words, int count) {
#pragma HLS INLINE off
    for(int i=0;i<count;++i) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=1 max=1940736
        words.write(memory[i]);
    }
}

void matrix_unpack(hls::stream<ap_uint<256>> &words,
                    hls::stream<ap_uint<168>> &records,int count) {
#pragma HLS INLINE off
    for(int base=0;base<count;base+=32) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=92416
        const ap_uint<6> size=count-base<32?count-base:32;
        const ap_uint<6> beats=(size*21+31)/32;
        ap_uint<6> consumed=1;
        ap_uint<256> first=words.read(),second=0;
        if(beats>1) {second=words.read();consumed=2;}
        ap_uint<5> offset=0;
        for(ap_uint<6> index=0;index<size;++index) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=1 max=32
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
}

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

void matrix_pipeline(const ap_uint<256> *weights,
                     const ap_uint<256> activation[max_blocks],
                     const float scales[max_blocks], float output[matrix_max_rows],
                     int rows,int k_blocks,int &error) {
#pragma HLS INLINE off
#pragma HLS DATAFLOW
    hls::stream<ap_uint<256>> words("matrix_words");
    hls::stream<ap_uint<168>> records("matrix_records");
#pragma HLS STREAM variable=words depth=16
#pragma HLS STREAM variable=records depth=16
    const int count=rows*k_blocks;
    matrix_load_words(weights,words,(count*21+31)/32);
    matrix_unpack(words,records,count);
    matrix_compute(records,activation,scales,output,rows,k_blocks,error);
}
}

int sparse24_gemv_matrix(const ap_uint<256> *weights,const ap_uint<256> *xq,
                         const ap_uint<16> *xs,float *y,int rows,int k_blocks) {
#pragma HLS INTERFACE m_axi port=weights offset=slave bundle=weights depth=4096 max_read_burst_length=64 num_read_outstanding=2
#pragma HLS INTERFACE m_axi port=xq offset=slave bundle=activation depth=304 max_read_burst_length=16 num_read_outstanding=2
#pragma HLS INTERFACE m_axi port=xs offset=slave bundle=activation depth=304 max_read_burst_length=16 num_read_outstanding=2
#pragma HLS INTERFACE m_axi port=y offset=slave bundle=result depth=9728 max_write_burst_length=16 num_write_outstanding=2
#pragma HLS INTERFACE s_axilite port=weights bundle=control
#pragma HLS INTERFACE s_axilite port=xq bundle=control
#pragma HLS INTERFACE s_axilite port=xs bundle=control
#pragma HLS INTERFACE s_axilite port=y bundle=control
#pragma HLS INTERFACE s_axilite port=rows bundle=control
#pragma HLS INTERFACE s_axilite port=k_blocks bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control
    if(rows<1||rows>matrix_max_rows||k_blocks<1||k_blocks>max_blocks) return 1;
    ap_uint<256> activation[max_blocks];
    float scales[max_blocks],output[matrix_max_rows];
#pragma HLS BIND_STORAGE variable=activation type=ram_1p impl=bram
#pragma HLS BIND_STORAGE variable=scales type=ram_1p impl=bram
#pragma HLS BIND_STORAGE variable=output type=ram_1p impl=bram
    bool bad=false;
    for(int block=0;block<k_blocks;++block) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=1 max=304
        activation[block]=xq[block];
        const ap_uint<16> bits=xs[block];
        const bool invalid=bits.range(14,10)==31;
        bad|=invalid;
        scales[block]=invalid?0.0f:half_value(bits);
    }
    int error=0;
    matrix_pipeline(weights,activation,scales,output,rows,k_blocks,error);
    if(bad) error=3;
    for(int row=0;row<rows;++row) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=1 max=9728
        y[row]=error?0.0f:output[row];
    }
    return error;
}
