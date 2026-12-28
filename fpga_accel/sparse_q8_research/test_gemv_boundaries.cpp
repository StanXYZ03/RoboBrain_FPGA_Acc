#include "sparse_gemv_tile.h"
#include <cstdint>
#include <iostream>
#include <vector>

int main() {
    const int pairs[6][2]={{0,1},{0,2},{0,3},{1,2},{1,3},{2,3}};
    int cases=0;
    for(int count=1;count<=64;++count) {
        std::vector<ap_uint<256>> x(304),sparse(2584),dense(2584);
        std::vector<ap_uint<16>> xs(304);
        std::vector<unsigned char> a(count*21,0),b(count*34,0);
        int reference=0;
        for(int block=0;block<count;++block) {
            a[block*21]=b[block*34]=0;
            a[block*21+1]=b[block*34+1]=0x3c;
            xs[block]=0x3c00;
            std::uint32_t codebits=0;
            for(int group=0;group<8;++group) {
                int code=(block+group)%6;
                codebits|=std::uint32_t(code)<<(3*group);
                for(int j=0;j<4;++j) {
                    int value=((block+group*3+j)%15)-7;
                    x[block].range((group*4+j)*8+7,(group*4+j)*8)=ap_int<8>(value);
                }
                for(int side=0;side<2;++side) {
                    int weight=side?-3:2;
                    int position=group*4+pairs[code][side];
                    int value=((block+group*3+pairs[code][side])%15)-7;
                    a[block*21+5+group*2+side]=static_cast<unsigned char>(weight);
                    b[block*34+2+position]=static_cast<unsigned char>(weight);
                    reference+=weight*value;
                }
            }
            for(int i=0;i<3;++i) a[block*21+2+i]=(codebits>>(8*i))&255;
        }
        for(size_t i=0;i<a.size();++i) sparse[i/32].range((i%32)*8+7,(i%32)*8)=a[i];
        for(size_t i=0;i<b.size();++i) dense[i/32].range((i%32)*8+7,(i%32)*8)=b[i];
        float ys[8]={},yd[8]={};
        if(sparse24_gemv_tile(sparse.data(),x.data(),xs.data(),ys,1,count)||
           dense_q8_gemv_tile(dense.data(),x.data(),xs.data(),yd,1,count)||
           ys[0]!=float(reference)||yd[0]!=float(reference)) {
            std::cerr<<"FAIL record_count="<<count<<" reference="<<reference<<" sparse="<<ys[0]<<" dense="<<yd[0]<<'\n';
            return 1;
        }
        cases+=2;
    }
    std::cout<<"PASS record_counts=1..64 matched_cases="<<cases<<'\n';
    return 0;
}
