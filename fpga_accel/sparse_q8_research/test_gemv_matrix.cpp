#include "sparse_gemv_matrix.h"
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

#ifndef MATRIX_TEST
#define MATRIX_TEST 1
#endif

template<class T> std::vector<T> read_values(const std::string &path) {
    std::ifstream f(path,std::ios::binary|std::ios::ate);
    if(!f) throw std::runtime_error("missing fixture "+path);
    const auto size=f.tellg();
    if(size<0||size_t(size)%sizeof(T)) throw std::runtime_error("fixture alignment");
    std::vector<T> result(size_t(size)/sizeof(T));
    f.seekg(0); f.read(reinterpret_cast<char*>(result.data()),size);
    if(!f) throw std::runtime_error("short fixture");
    return result;
}

std::uint32_t bits(float value) {
    std::uint32_t result; std::memcpy(&result,&value,4); return result;
}

int main(int argc,char **argv) {
    if(argc!=4) return 2;
    try {
        std::string outpath=argv[2];
        if(std::ifstream(outpath).good()) outpath+=".post.csv";
        if(std::ifstream(outpath).good()) throw std::runtime_error("no overwrite");
        const std::string dir=argv[1];
        std::ifstream index(dir+"/"+argv[3]);
        std::ofstream output(outpath);
        if(!index||!output) throw std::runtime_error("paths unavailable");
        output<<std::setprecision(17)<<"case,repeat,warmup,rows,k_blocks,status,output_row,actual,oracle,abs_error,rounding_bound,banked_bits_equal\n";
        std::string name;
        int rows,blocks,expected,comparable,cases=0,calls=0,checked=0;
        while(index>>name>>rows>>blocks>>expected>>comparable) {
            if(!MATRIX_TEST&&!comparable) continue;
            const std::string stem=dir+"/"+name;
            auto packed=read_values<unsigned char>(stem+".sparse.bin");
            auto activation=read_values<unsigned char>(stem+".xq.bin");
            auto scale=read_values<unsigned char>(stem+".xs.bin");
            std::vector<ap_uint<256>> weights(1940736),x(304);
            std::vector<ap_uint<16>> xs(304);
            for(size_t i=0;i<packed.size();++i) weights[i/32].range(8*(i%32)+7,8*(i%32))=packed[i];
            for(size_t i=0;i<activation.size();++i) x[i/32].range(8*(i%32)+7,8*(i%32))=activation[i];
            for(size_t i=0;i<scale.size();++i) xs[i/2].range(8*(i%2)+7,8*(i%2))=scale[i];
            for(int repeat=0;repeat<4;++repeat) {
                std::vector<float> y(9728+1,-321.0f);
                int status=0;
                if(MATRIX_TEST) {
                    status=sparse24_gemv_matrix(weights.data(),x.data(),xs.data(),y.data(),rows,blocks);
                    ++calls;
                } else {
                    for(int base=0;base<rows;base+=8) {
                        const int count=std::min(8,rows-base);
                        const size_t offset=size_t(base)*blocks*21,length=size_t(count)*blocks*21;
                        std::vector<ap_uint<256>> tile(2584);
                        for(size_t i=0;i<length;++i) tile[i/32].range(8*(i%32)+7,8*(i%32))=packed[offset+i];
                        status|=sparse24_gemv_tile(tile.data(),x.data(),xs.data(),y.data()+base,count,blocks);
                        ++calls;
                    }
                }
                if(status!=expected) throw std::runtime_error("status "+name);
                if(y.back()!=-321.0f) throw std::runtime_error("output overrun");
                if(expected==1) {
                    for(float value:y) if(value!=-321.0f) throw std::runtime_error("invalid shape wrote output");
                    output<<name<<','<<repeat<<','<<(repeat==0)<<','<<rows<<','<<blocks<<','<<status<<",-1,0,0,0,0,1\n";
                } else if(expected) {
                    for(int row=0;row<rows;++row) if(y[row]!=0) throw std::runtime_error("invalid data not zeroed");
                    output<<name<<','<<repeat<<','<<(repeat==0)<<','<<rows<<','<<blocks<<','<<status<<",-1,0,0,0,0,1\n";
                } else {
                    auto oracle=read_values<double>(stem+".oracle.bin");
                    auto l1=read_values<double>(stem+".l1.bin");
                    auto banked=read_values<float>(stem+".banked.bin");
                    if(oracle.size()!=size_t(rows)||l1.size()!=size_t(rows)||banked.size()!=size_t(rows)) throw std::runtime_error("reference shape");
                    const int operations=1+(blocks+7)/8+3;
                    const double epsilon=std::ldexp(1.,-24),gamma=operations*epsilon/(1-operations*epsilon);
                    for(int row=0;row<rows;++row) {
                        const double error=std::abs(double(y[row])-oracle[row]);
                        const double bound=gamma*l1[row]+1e-30;
                        const bool exact=bits(y[row])==bits(banked[row]);
                        if(!std::isfinite(y[row])||error>bound||!exact) throw std::runtime_error("numerical mismatch "+name);
                        output<<name<<','<<repeat<<','<<(repeat==0)<<','<<rows<<','<<blocks<<','<<status<<','<<row<<','<<y[row]<<','<<oracle[row]<<','<<error<<','<<bound<<','<<exact<<'\n';
                        ++checked;
                    }
                }
            }
            ++cases;
        }
        if(!index.eof()||!cases) throw std::runtime_error("case parse");
        std::cout<<"PASS cases="<<cases<<" calls="<<calls<<" checked_rows="<<checked<<'\n';
        return 0;
    } catch(const std::exception &e) {std::cerr<<"FAIL "<<e.what()<<'\n';return 1;}
}
