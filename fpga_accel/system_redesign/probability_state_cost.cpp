#include <cstdint>

static uint64_t divide_mersenne(uint64_t x) {
#pragma HLS INLINE
    uint64_t q = (x >> 16) + (x >> 32);
    uint32_t r = uint32_t(x & 65535u) + uint32_t((x >> 16) & 65535u) + uint32_t(x >> 32);
    if (r >= 131070u) { r -= 131070u; q += 2; }
    if (r >= 65535u) { r -= 65535u; ++q; }
    return q + uint64_t(r >= 32768u);
}

uint32_t fixed_probability_product_lane(uint16_t a, uint16_t b) {
#pragma HLS PIPELINE II=1
    return uint32_t(divide_mersenne(uint64_t(a) * b));
}

uint64_t fixed_probability_mass_lane(uint16_t alpha, uint16_t beta, uint32_t mass, uint32_t local) {
#pragma HLS PIPELINE II=1
    const uint32_t max_mass = 352u * 65535u;
    if (mass > max_mass || local > 32u * 65535u) return 0;
    uint32_t m = mass & ((1u << 25)-1), s = local & ((1u << 21)-1);
    uint64_t updated = divide_mersenne(uint64_t(alpha) * m) + divide_mersenne(uint64_t(beta) * s);
    if (updated > max_mass) return 0;
    return (uint64_t(1) << 32) | uint32_t(updated);
}

uint64_t probability_mass_ratio_encoder(uint32_t n) {
#pragma HLS PIPELINE II=1
    if (n > 352u * 65535u) return 0;
    if (!n) return uint64_t(1) << 32;
    n &= (1u << 25)-1;
    unsigned k = 0;
    for (unsigned i=1; i<=24; ++i) {
#pragma HLS UNROLL
        if (n >> i) k=i;
    }
    bool boundary = k>=15 && n >= (65535u << (k-15));
    unsigned exponent = k+111+unsigned(boundary);
    uint64_t x = uint64_t(n) << (39-k-unsigned(boundary));
    uint32_t mantissa = uint32_t(divide_mersenne(x));
    if (mantissa >= (1u << 24)) { mantissa >>= 1; ++exponent; }
    return (uint64_t(1)<<32) | uint32_t((exponent<<23) | (mantissa & 0x7fffffu));
}

uint32_t fp32_probability_mass_lane(uint32_t alpha, uint32_t beta, uint32_t mass, uint32_t local) {
#pragma HLS PIPELINE II=1
    union Word { uint32_t bits; float value; } a,b,m,s,r;
    a.bits=alpha; b.bits=beta; m.bits=mass; s.bits=local;
    float left=a.value*m.value;
    float right=b.value*s.value;
    r.value=left+right;
    return r.bits;
}
