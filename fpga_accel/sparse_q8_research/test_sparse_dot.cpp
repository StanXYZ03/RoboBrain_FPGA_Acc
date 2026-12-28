#include "sparse_dot.h"
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    std::ifstream f(argv[1], std::ios::binary);
    if (!f) return 3;
    unsigned char bytes[57];
    int cases = 0;
    while (f.read(reinterpret_cast<char *>(bytes), sizeof(bytes))) {
        ap_uint<168> block=0;
        ap_uint<256> x=0;
        for(int i=0;i<21;++i) block.range(8*i+7,8*i)=bytes[i];
        for(int i=0;i<32;++i) x.range(8*i+7,8*i)=bytes[21+i];
        std::int32_t expected;
        std::memcpy(&expected,bytes+53,4);
        ap_int<21> actual;
        if(sparse24_dot(block,x,&actual)!=0 || actual.to_int()!=expected) {
            std::cerr<<"FAIL real case "<<cases<<" expected "<<expected<<" actual "<<actual<<'\n';return 4;
        }
        ++cases;
    }
    if(cases!=64||!f.eof()||f.gcount()!=0) return 5;
    //Six legal pairs, full INT8 extremes, all-zero and reserved-code rejection.
    const int pairs[6][2]={{0,1},{0,2},{0,3},{1,2},{1,3},{2,3}};
    for(int code=0;code<6;++code) {
        ap_uint<168> b=0;ap_uint<256>x=0;int expected=0;
        for(int g=0;g<8;++g) {
            b.range(16+3*g+2,16+3*g)=code;
            b.range(40+16*g+7,40+16*g)=ap_int<8>(-128);
            b.range(40+16*g+15,40+16*g+8)=ap_int<8>(127);
            for(int j=0;j<4;++j) x.range(8*(4*g+j)+7,8*(4*g+j))=ap_int<8>(j-2);
            expected+=-128*(pairs[code][0]-2)+127*(pairs[code][1]-2);
        }
        ap_int<21>actual;
        if(sparse24_dot(b,x,&actual)!=0||actual.to_int()!=expected)return 6;
    }
    for(int code=6;code<8;++code) {
        ap_uint<168>b=0;b.range(18,16)=code;ap_int<21>actual=1;
        if(sparse24_dot(b,ap_uint<256>(0),&actual)!=1||actual!=0)return 7;
    }
    ap_int<21>zero=1;
    if(sparse24_dot(ap_uint<168>(0),ap_uint<256>(0),&zero)!=0||zero!=0)return 8;
    std::cout<<"PASS real_cases=64 synthetic_legal=6 invalid=2 zero=1 total=73\n";
    return 0;
}
