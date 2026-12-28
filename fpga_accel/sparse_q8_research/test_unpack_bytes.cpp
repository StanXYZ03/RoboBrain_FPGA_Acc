#include UNPACK_SOURCE
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

int main(int argc,char **argv) {
    if(argc!=2 || std::ifstream(argv[1]).good()) return 2;
    try {
        std::ofstream log(argv[1]);
        log<<"records,pattern,input_beats,remaining_guard_beats,output_records,bytes_checked,checksum\n";
        std::vector<int> counts;
        for(int count=0;count<=97;++count) counts.push_back(count);
        counts.push_back(1360); counts.push_back(5168);
        int calls=0;
        std::uint64_t checked=0;
        for(int count:counts) for(int pattern=0;pattern<3;++pattern) {
            const int beats=(count*21+31)/32;
            std::vector<unsigned char> bytes(beats*32);
            std::uint32_t state=2026111901u+count;
            for(auto &byte:bytes) {
                state^=state<<13; state^=state>>17; state^=state<<5;
                byte=pattern==0?0:(pattern==1?255:state&255);
            }
            hls::stream<ap_uint<256>> words;
            hls::stream<ap_uint<168>> records;
            for(int beat=0;beat<beats;++beat) {
                ap_uint<256> word=0;
                for(int i=0;i<32;++i) word.range(8*i+7,8*i)=bytes[32*beat+i];
                words.write(word);
            }
            const ap_uint<256> guard=~ap_uint<256>(0);
            for(int i=0;i<4;++i) words.write(guard);
            matrix_unpack(words,records,count);
            if(words.size()!=4 || records.size()!=count) throw std::runtime_error("beat/record count differs");
            std::uint64_t checksum=14695981039346656037ull;
            for(int i=0;i<count;++i) {
                const auto record=records.read();
                for(int byte=0;byte<21;++byte) {
                    const unsigned actual=record.range(8*byte+7,8*byte).to_uint();
                    if(actual!=bytes[21*i+byte]) throw std::runtime_error("record bytes differ");
                    checksum=(checksum^actual)*1099511628211ull;
                    ++checked;
                }
            }
            for(int i=0;i<4;++i) if(words.read()!=guard) throw std::runtime_error("input guard overwritten");
            if(!words.empty() || !records.empty()) throw std::runtime_error("stream not drained");
            log<<count<<','<<pattern<<','<<beats<<",4,"<<count<<','<<count*21<<','<<checksum<<'\n';
            ++calls;
        }
        std::cout<<"PASS calls="<<calls<<" bytes_checked="<<checked<<'\n';
        return 0;
    } catch(const std::exception &error) {
        std::cerr<<"FAIL "<<error.what()<<'\n';
        return 1;
    }
}
