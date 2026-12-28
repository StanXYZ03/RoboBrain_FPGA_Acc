#pragma once
#include <cstdint>
#include <cstring>
#include <cmath>
static uint32_t rng_state=0x6b419dc7;
static uint32_t random_u32(){rng_state^=rng_state<<13;rng_state^=rng_state>>17;rng_state^=rng_state<<5;return rng_state;}
static float from_bits(uint32_t u){float f;std::memcpy(&f,&u,4);return f;}
static uint32_t to_bits(float f){uint32_t u;std::memcpy(&u,&f,4);return u;}
// Independent scalar half decode through double ldexp; no DUT bit normalizer.
static float half_reference(uint16_t h){
    unsigned e=(h>>10)&31,f=h&1023;double value;
    if(e==31)value=f?NAN:INFINITY;
    else if(e==0)value=std::ldexp(double(f),-24);
    else value=std::ldexp(double(1024+f),int(e)-25);
    return float((h&32768)?-value:value);
}
static uint32_t hf_reference(uint32_t x,uint16_t h){volatile float a=from_bits(x),b=half_reference(h);volatile float p=a*b;return to_bits(p);}
static uint32_t fi_reference(uint32_t x,int i){volatile float a=from_bits(x),b=float(i);volatile float p=a*b;return to_bits(p);}
static bool same_ieee(uint32_t got,uint32_t ref){
    const bool gn=(got&0x7fffffff)>0x7f800000,rn=(ref&0x7fffffff)>0x7f800000;
    return (gn&&rn)||got==ref;
}
