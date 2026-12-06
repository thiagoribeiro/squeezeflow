// Same IQ2 magnitudes and BF16/RNE as kernel_grouped.cc. Only parsing and
// scheduling change: unroll four selectors; optionally read aligned words.
#include <stdint.h>
#if IQ2_VECTOR_AIE
#include <aie_api/aie.hpp>
#endif

static uint32_t fast_u32(const uint8_t *p) {
#if IQ2_FAST_ALIGNED && IQ2_VECTOR_AIE
    return *reinterpret_cast<const uint32_t *>(p);
#else
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) |
           (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
#endif
}

static uint16_t fast_positive(uint32_t product, int power) {
    if (!product) return 0;
    const unsigned msb = 31 - __builtin_clz(product);
    const uint32_t bits = (uint32_t(power + int(msb) + 127) << 23) |
                         ((product << (23 - msb)) & 0x7fffff);
    return uint16_t((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

extern "C" void iq2_decode(const uint8_t *input, uint16_t *output) {
    for (unsigned block = 0; block < 4; ++block) {
        const uint8_t *p = input + block * IQ2_BLOCK_BYTES;
        const uint16_t half = uint16_t(p[0]) | (uint16_t(p[1]) << 8);
        const unsigned exponent = (half >> 10) & 31;
        const unsigned mantissa = (half & 1023) + (exponent ? 1024 : 0);
        const int power = exponent ? int(exponent) - 28 : -27;
        for (unsigned group = 0; group < 8; ++group) {
            const uint8_t *q = p + (IQ2_FAST_ALIGNED ? 4 : 2) + group * 8;
            const uint32_t metadata = fast_u32(q + 4);
#if IQ2_FAST_ALIGNED
            const uint32_t indices = fast_u32(q);
#endif
            const unsigned base = mantissa * (2 * (metadata >> 28) + 1);
            const uint16_t v8 = exponent == 31 ? 0x7fc0 : fast_positive(base * 8, power);
            const uint16_t v25 = exponent == 31 ? 0x7fc0 : fast_positive(base * 25, power);
            const uint16_t v43 = exponent == 31 ? 0x7fc0 : fast_positive(base * 43, power);
            uint32_t mask8 = 0, mask25 = 0, sign_bits = 0;
#if defined(__clang__)
#pragma clang loop unroll(full)
#elif defined(__GNUC__)
#pragma GCC unroll 4
#endif
            for (unsigned lane = 0; lane < 4; ++lane) {
#if IQ2_FAST_ALIGNED
                const unsigned index = (indices >> (8 * lane)) & 255;
#else
                const unsigned index = q[lane];
#endif
                const unsigned signs = IQ2_SIGNS[(metadata >> (7 * lane)) & 127];
                const uint16_t masks = IQ2_MASKS[index];
                mask8 |= uint32_t(masks & 255) << (lane * 8);
                mask25 |= uint32_t(masks >> 8) << (lane * 8);
                sign_bits |= uint32_t(signs) << (lane * 8);
            }
            if (half & 0x8000) sign_bits = ~sign_bits;
#if IQ2_VECTOR_AIE
            auto values = aie::select(v43, v25, aie::mask<32>::from_uint32(mask25));
            values = aie::select(values, v8, aie::mask<32>::from_uint32(mask8));
            const auto sign = aie::select(uint16_t(0), uint16_t(0x8000), aie::mask<32>::from_uint32(sign_bits));
            aie::store_v(output + block * 256 + group * 32, aie::bit_xor(values, sign));
#else
            for (unsigned j = 0; j < 32; ++j) {
                const uint16_t value = (mask8 >> j) & 1 ? v8 : (mask25 >> j) & 1 ? v25 : v43;
                output[block * 256 + group * 32 + j] = value ^ (((sign_bits >> j) & 1) << 15);
            }
#endif
        }
    }
}
