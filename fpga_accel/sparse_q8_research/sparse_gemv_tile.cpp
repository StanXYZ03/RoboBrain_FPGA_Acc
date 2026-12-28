#include "sparse_gemv_tile.h"
#include <hls_stream.h>
#include <cstdint>

namespace {
constexpr int max_rows=8, max_blocks=304;

float half_value(ap_uint<16> bits) {
#pragma HLS INLINE
    ap_uint<32> value=0;
    value[31]=bits[15];
    const unsigned exponent=bits.range(14,10).to_uint();
    unsigned mantissa=bits.range(9,0).to_uint();
    if(exponent==0) {
        if(mantissa) {
            unsigned shift=0;
            for(int i=0;i<10;++i) {
#pragma HLS UNROLL
                if((mantissa&1024)==0) { mantissa<<=1; ++shift; }
            }
            value.range(30,23)=113-shift;
            value.range(22,13)=mantissa&1023;
        }
    } else {
        value.range(30,23)=exponent+112;
        value.range(22,13)=mantissa;
    }
    union { std::uint32_t u; float f; } convert;
    convert.u=value.to_uint();
    return convert.f;
}

void load_words(const ap_uint<256> *memory, hls::stream<ap_uint<256>> &words, int count) {
#pragma HLS INLINE off
    for(int i=0;i<count;++i) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=1 max=2584
        words.write(memory[i]);
    }
}

// Groups end on beat boundaries: 32 sparse records=21 beats;16 dense=17 beats.
template<int bytes>
void unpack_words(hls::stream<ap_uint<256>> &words,
                  hls::stream<ap_uint<bytes*8>> &blocks, int count) {
#pragma HLS INLINE off
    const int group_size=bytes==21?32:16;
    for(int base=0;base<count;base+=group_size) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=152
        const ap_uint<6> records=(count-base<group_size)?count-base:group_size;
        ap_uint<256> first=words.read();
        if(bytes==34) {
            for(ap_uint<5> index=0;index<records;++index) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=1 max=16
                const ap_uint<256> second=words.read();
                const ap_uint<512> pair=(ap_uint<512>(second)<<256)|first;
                const ap_uint<9> shift=ap_uint<9>(index)<<4;
                const ap_uint<512> aligned=pair>>shift;
                blocks.write(aligned.range(bytes*8-1,0));
                first=second;
            }
        } else {
            const ap_uint<6> beats=(records*21+31)/32;
            ap_uint<6> consumed=1;
            ap_uint<256> second=0;
            if(beats>1) {second=words.read();consumed=2;}
            ap_uint<5> offset=0;
            for(ap_uint<6> index=0;index<records;++index) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=1 max=32
                const ap_uint<512> pair=(ap_uint<512>(second)<<256)|first;
                const ap_uint<8> shift=ap_uint<8>(offset)<<3;
                const ap_uint<512> aligned=pair>>shift;
                blocks.write(aligned.range(bytes*8-1,0));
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
}

template<bool sparse>
int integer_dot(ap_uint<sparse?168:272> record, ap_uint<256> activation, bool &invalid) {
#pragma HLS INLINE
    ap_int<16> product[sparse?16:32];
#pragma HLS ARRAY_PARTITION variable=product complete
    for(int group=0;group<8;++group) {
#pragma HLS UNROLL
        ap_int<8> local[4];
#pragma HLS ARRAY_PARTITION variable=local complete
        for(int j=0;j<4;++j) {
#pragma HLS UNROLL
            local[j]=activation.range(32*group+8*j+7,32*group+8*j);
        }
        if(sparse) {
            unsigned a=0,b=1;
            const unsigned code=record.range(16+3*group+2,16+3*group).to_uint();
            switch(code) {
                case 0:break;
                case 1:b=2;break;
                case 2:b=3;break;
                case 3:a=1;b=2;break;
                case 4:a=1;b=3;break;
                case 5:a=2;b=3;break;
                default:invalid=true;break;
            }
            const ap_int<8> w0=record.range(40+16*group+7,40+16*group);
            const ap_int<8> w1=record.range(40+16*group+15,40+16*group+8);
            const ap_int<16> p0=w0*local[a];
            const ap_int<16> p1=w1*local[b];
#pragma HLS BIND_OP variable=p0 op=mul impl=dsp latency=2
#pragma HLS BIND_OP variable=p1 op=mul impl=dsp latency=2
            product[2*group]=p0;
            product[2*group+1]=p1;
        } else {
            for(int j=0;j<4;++j) {
#pragma HLS UNROLL
                const ap_int<8> weight=record.range(16+32*group+8*j+7,16+32*group+8*j);
                const ap_int<16> p=weight*local[j];
#pragma HLS BIND_OP variable=p op=mul impl=dsp latency=2
                product[4*group+j]=p;
            }
        }
    }
    ap_int<32> sum=0;
    for(int i=0;i<(sparse?16:32);++i) {
#pragma HLS UNROLL
        sum+=ap_int<32>(product[i]);
    }
    return sum.to_int();
}

template<bool sparse>
void compute(hls::stream<ap_uint<sparse?168:272>> &blocks,
             const ap_uint<256> activation[max_blocks], const float scales[max_blocks],
             float output[max_rows], int rows, int k_blocks, int &error) {
#pragma HLS INLINE off
    bool invalid_code=false,invalid_scale=false;
    for(int row=0;row<rows;++row) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=8
        float ring[8]={};
#pragma HLS ARRAY_PARTITION variable=ring complete
        for(int block=0;block<k_blocks;++block) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=1 max=304
            const auto record=blocks.read();
            const ap_uint<16> scale_bits=record.range(15,0);
            const bool bad=scale_bits.range(14,10)==31;
            invalid_scale|=bad;
            const int dot=integer_dot<sparse>(record,activation[block],invalid_code);
            const float scale=(bad?0.0f:half_value(scale_bits))*scales[block];
            const float term=float(dot)*scale;
            const float next=ring[0]+term;
            for(int i=0;i<7;++i) {
#pragma HLS UNROLL
                ring[i]=ring[i+1];
            }
            ring[7]=next;
        }
        const float s0=ring[0]+ring[1],s1=ring[2]+ring[3];
        const float s2=ring[4]+ring[5],s3=ring[6]+ring[7];
        output[row]=(s0+s1)+(s2+s3);
    }
    error=invalid_code?2:(invalid_scale?3:0);
}

template<bool sparse>
void pipeline(const ap_uint<256> *weights, const ap_uint<256> activation[max_blocks],
              const float scales[max_blocks], float output[max_rows],
              int rows,int k_blocks,int &error) {
#pragma HLS INLINE off
#pragma HLS DATAFLOW
    hls::stream<ap_uint<256>> words("words");
    hls::stream<ap_uint<sparse?168:272>> records("records");
#pragma HLS STREAM variable=words depth=16
#pragma HLS STREAM variable=records depth=16
    const int count=rows*k_blocks;
    load_words(weights,words,(count*(sparse?21:34)+31)/32);
    unpack_words<sparse?21:34>(words,records,count);
    compute<sparse>(records,activation,scales,output,rows,k_blocks,error);
}

template<bool sparse>
int execute(const ap_uint<256> *weights,const ap_uint<256> *xq,const ap_uint<16> *xs,
            float *y,int rows,int k_blocks) {
#pragma HLS INLINE
    if(rows<1||rows>max_rows||k_blocks<1||k_blocks>max_blocks) return 1;
    ap_uint<256> activation[max_blocks];
    float scales[max_blocks],output[max_rows];
#pragma HLS BIND_STORAGE variable=activation type=ram_1p impl=bram
#pragma HLS BIND_STORAGE variable=scales type=ram_1p impl=bram
    bool bad=false;
    for(int i=0;i<k_blocks;++i) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=1 max=304
        activation[i]=xq[i];
        const ap_uint<16> bits=xs[i];
        const bool invalid=bits.range(14,10)==31;
        bad|=invalid;
        scales[i]=invalid?0.0f:half_value(bits);
    }
    int error=0;
    pipeline<sparse>(weights,activation,scales,output,rows,k_blocks,error);
    if(bad) error=3;
    for(int i=0;i<rows;++i) {
#pragma HLS PIPELINE II=1
        y[i]=error?0.0f:output[i];
    }
    return error;
}
}

int sparse24_gemv_tile(const ap_uint<256> *weights,const ap_uint<256> *xq,
                       const ap_uint<16> *xs,float *y,int rows,int k_blocks) {
#pragma HLS INTERFACE m_axi port=weights offset=slave bundle=weights depth=2584 max_read_burst_length=64 num_read_outstanding=2
#pragma HLS INTERFACE m_axi port=xq offset=slave bundle=activation depth=304 max_read_burst_length=16 num_read_outstanding=2
#pragma HLS INTERFACE m_axi port=xs offset=slave bundle=activation depth=304 max_read_burst_length=16 num_read_outstanding=2
#pragma HLS INTERFACE m_axi port=y offset=slave bundle=result depth=8 max_write_burst_length=16 num_write_outstanding=2
#pragma HLS INTERFACE s_axilite port=weights bundle=control
#pragma HLS INTERFACE s_axilite port=xq bundle=control
#pragma HLS INTERFACE s_axilite port=xs bundle=control
#pragma HLS INTERFACE s_axilite port=y bundle=control
#pragma HLS INTERFACE s_axilite port=rows bundle=control
#pragma HLS INTERFACE s_axilite port=k_blocks bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control
    return execute<true>(weights,xq,xs,y,rows,k_blocks);
}

int dense_q8_gemv_tile(const ap_uint<256> *weights,const ap_uint<256> *xq,
                      const ap_uint<16> *xs,float *y,int rows,int k_blocks) {
#pragma HLS INTERFACE m_axi port=weights offset=slave bundle=weights depth=2584 max_read_burst_length=64 num_read_outstanding=2
#pragma HLS INTERFACE m_axi port=xq offset=slave bundle=activation depth=304 max_read_burst_length=16 num_read_outstanding=2
#pragma HLS INTERFACE m_axi port=xs offset=slave bundle=activation depth=304 max_read_burst_length=16 num_read_outstanding=2
#pragma HLS INTERFACE m_axi port=y offset=slave bundle=result depth=8 max_write_burst_length=16 num_write_outstanding=2
#pragma HLS INTERFACE s_axilite port=weights bundle=control
#pragma HLS INTERFACE s_axilite port=xq bundle=control
#pragma HLS INTERFACE s_axilite port=xs bundle=control
#pragma HLS INTERFACE s_axilite port=y bundle=control
#pragma HLS INTERFACE s_axilite port=rows bundle=control
#pragma HLS INTERFACE s_axilite port=k_blocks bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control
    return execute<false>(weights,xq,xs,y,rows,k_blocks);
}
