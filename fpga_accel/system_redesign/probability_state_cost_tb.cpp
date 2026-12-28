#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>

uint32_t fixed_probability_product_lane(uint16_t,uint16_t);
uint64_t fixed_probability_mass_lane(uint16_t,uint16_t,uint32_t,uint32_t);
uint64_t probability_mass_ratio_encoder(uint32_t);
uint32_t fp32_probability_mass_lane(uint32_t,uint32_t,uint32_t,uint32_t);

static uint32_t bits(float x) { uint32_t b; std::memcpy(&b,&x,4); return b; }
static uint64_t rounded(uint64_t n) { return (n+32767u)/65535u; }

int main() {
    std::mt19937 rng(2026113017u);
    uint32_t factors[]={0,1,2,768,16000,32767,32768,65534,65535};
    unsigned products=0,masses=0,ratios=0,floats=0;
#ifdef BOUNDED_COSIM
    const uint32_t product_limit=32, ratio_limit=128, random_limit=128;
#else
    const uint32_t product_limit=65536, ratio_limit=(1u<<25), random_limit=8192;
#endif
    for(uint32_t a=0;a<product_limit;++a) for(uint32_t b:factors) {
        if(fixed_probability_product_lane(uint16_t(a),uint16_t(b))!=rounded(uint64_t(a)*b)) return 2;
        ++products;
    }
    for(uint32_t i=0;i<random_limit;++i) {
        uint32_t a=rng()&65535u,b=rng()&65535u;
        uint32_t m=rng()%((1u<<25)+1u),s=rng()%((1u<<21)+1u);
        uint64_t total=rounded(uint64_t(a)*m)+rounded(uint64_t(b)*s);
        bool valid=m<=352u*65535u && s<=32u*65535u && total<=352u*65535u;
        uint64_t expected=valid?((uint64_t(1)<<32)|uint32_t(total)):0;
        if(fixed_probability_mass_lane(uint16_t(a),uint16_t(b),m,s)!=expected) return 3;
        ++masses;
        float af=float(a)/65535.0f,bf=float(b)/65535.0f,mf=float(m)/65535.0f,sf=float(s)/65535.0f;
        float left=af*mf,right=bf*sf,result=left+right;
        if(fp32_probability_mass_lane(bits(af),bits(bf),bits(mf),bits(sf))!=bits(result)) return 4;
        ++floats;
    }
    for(uint32_t i=0;i<ratio_limit;++i) {
        uint32_t n=i;
#ifdef BOUNDED_COSIM
        if(i>=64) n=rng()%((1u<<25)+1u);
#endif
        uint64_t expected=n<=352u*65535u?((uint64_t(1)<<32)|bits(float(double(n)/65535.0))):0;
        if(probability_mass_ratio_encoder(n)!=expected) {std::cerr<<"ratio mismatch "<<n<<"\n";return 5;}
        ++ratios;
    }
    for(uint32_t n:{352u*65535u-1,352u*65535u,352u*65535u+1,0xffffffffu}) {
        uint64_t expected=n<=352u*65535u?((uint64_t(1)<<32)|bits(float(double(n)/65535.0))):0;
        if(probability_mass_ratio_encoder(n)!=expected)return 6;
        ++ratios;
    }
    std::cout<<"products="<<products<<" masses="<<masses<<" ratios="<<ratios
             <<" floats="<<floats<<" mismatches=0\n";
    return 0;
}
