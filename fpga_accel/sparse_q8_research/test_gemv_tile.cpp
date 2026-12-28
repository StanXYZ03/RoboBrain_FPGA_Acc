#include "sparse_gemv_tile.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef SPARSE_TEST
#define SPARSE_TEST 1
#endif

template<class T> std::vector<T> read_values(const std::string &path) {
    std::ifstream f(path,std::ios::binary|std::ios::ate);
    if(!f) throw std::runtime_error("missing fixture:"+path);
    const auto length=f.tellg();
    if(length<0||size_t(length)%sizeof(T)) throw std::runtime_error("fixture alignment");
    std::vector<T> values(size_t(length)/sizeof(T));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(values.data()),length);
    if(!f) throw std::runtime_error("short fixture");
    return values;
}

std::uint32_t bits(float value) {
    std::uint32_t result;
    std::memcpy(&result,&value,4);
    return result;
}

int main(int argc,char **argv) {
    if(argc!=3) return 2;
    try {
        // HLS co-simulation calls the C TB before and after RTL execution.
        std::string result_path=argv[2];
        if(std::ifstream(result_path).good()) result_path+=".post.csv";
        if(std::ifstream(result_path).good()) throw std::runtime_error("do not overwrite test results");
        const std::string dir=argv[1];
        std::ifstream index(dir+"/cases.txt");
        std::ofstream output(result_path);
        if(!index||!output) throw std::runtime_error("test paths unavailable");
        output<<std::setprecision(17)<<"case,repeat,warmup,rows,k_blocks,status,output_row,actual,oracle,abs_error,rounding_bound,banked_bits_equal\n";
        std::string name;
        int rows,blocks,sparse_status,dense_status,cases=0,checked_rows=0,exact_rows=0;
        while(index>>name>>rows>>blocks>>sparse_status>>dense_status) {
            const std::string stem=dir+"/"+name;
            auto packed=read_values<unsigned char>(stem+(SPARSE_TEST?".sparse.bin":".dense.bin"));
            auto activation=read_values<unsigned char>(stem+".xq.bin");
            auto scale=read_values<unsigned char>(stem+".xs.bin");
            std::vector<ap_uint<256>> weights(2584),x(304);
            std::vector<ap_uint<16>> xs(304);
            if(packed.size()%32||packed.size()>2584*32||activation.size()%32||activation.size()>304*32||scale.size()>304*2)
                throw std::runtime_error("fixture exceeds AXI depth");
            for(size_t i=0;i<packed.size();++i) weights[i/32].range(8*(i%32)+7,8*(i%32))=packed[i];
            for(size_t i=0;i<activation.size();++i) x[i/32].range(8*(i%32)+7,8*(i%32))=activation[i];
            for(size_t i=0;i<scale.size();++i) xs[i/2].range(8*(i%2)+7,8*(i%2))=scale[i];
            for(int repeat=0;repeat<4;++repeat) {
            float y[8];
            std::fill(y,y+8,-321.0f);
            const int status=SPARSE_TEST?sparse24_gemv_tile(weights.data(),x.data(),xs.data(),y,rows,blocks):
                dense_q8_gemv_tile(weights.data(),x.data(),xs.data(),y,rows,blocks);
            const int expected=SPARSE_TEST?sparse_status:dense_status;
            if(status!=expected) throw std::runtime_error("status mismatch:"+name);
            if(expected==1) {
                for(float value:y) if(value!=-321.0f) throw std::runtime_error("invalid shape wrote output");
                output<<name<<','<<repeat<<','<<(repeat==0)<<','<<rows<<','<<blocks<<','<<status<<",-1,0,0,0,0,1\n";
            } else if(expected) {
                for(int row=0;row<rows;++row) if(y[row]!=0.0f) throw std::runtime_error("invalid data not rejected");
                output<<name<<','<<repeat<<','<<(repeat==0)<<','<<rows<<','<<blocks<<','<<status<<",-1,0,0,0,0,1\n";
            } else {
                auto oracle=read_values<double>(stem+".oracle.bin");
                auto l1=read_values<double>(stem+".l1.bin");
                auto banked=read_values<float>(stem+".banked.bin");
                if(oracle.size()!=size_t(rows)||l1.size()!=size_t(rows)||banked.size()!=size_t(rows)) throw std::runtime_error("oracle shape");
                const int operations=1+(blocks+7)/8+3;
                const double epsilon=std::ldexp(1.,-24),gamma=operations*epsilon/(1-operations*epsilon);
                for(int row=0;row<rows;++row) {
                    const double bound=gamma*l1[row]+1e-30;
                    const double error=std::abs(double(y[row])-oracle[row]);
                    if(!std::isfinite(y[row])||error>bound) throw std::runtime_error("FP64 forward-error bound failed:"+name);
                    const bool exact=bits(y[row])==bits(banked[row]);
                    output<<name<<','<<repeat<<','<<(repeat==0)<<','<<rows<<','<<blocks<<','<<status<<','<<row<<','<<y[row]<<','<<oracle[row]<<','<<error<<','<<bound<<','<<exact<<'\n';
                    ++checked_rows;
                    exact_rows+=exact;
                }
            }
            }
            ++cases;
        }
        if(cases!=29||!index.eof()) throw std::runtime_error("case count differs");
        std::cout<<"PASS cases="<<cases<<" calls="<<cases*4<<" checked_rows="<<checked_rows<<" banked_exact_rows="<<exact_rows<<" sparse="<<SPARSE_TEST<<'\n';
        return 0;
    } catch(const std::exception &error) {
        std::cerr<<"FAIL "<<error.what()<<'\n';
        return 1;
    }
}
