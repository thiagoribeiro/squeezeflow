// IQ2_XXS -> BF16/RNE. Three rounded magnitudes per 32-weight group.
// IQ2_VECTOR_AIE selects native AIE2P selection; the host models its lanes.
#include <stdint.h>
#if IQ2_VECTOR_AIE
#include <aie_api/aie.hpp>
#endif

static uint32_t u32le(const uint8_t *p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) |
           (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

static uint16_t positive_bf16(uint32_t product, int power) {
    if (!product) return 0;
    const unsigned msb = 31 - __builtin_clz(product);
    const uint32_t bits = (uint32_t(power + int(msb) + 127) << 23) |
                         ((product << (23 - msb)) & 0x7fffff);
    return uint16_t((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

extern "C" void iq2_decode(const uint8_t *input, uint16_t *output) {
    for (unsigned block = 0; block < 4; ++block) {
        const uint8_t *p = input + block * (IQ2_LAYOUT_SOA ? 74 : 66);
        const uint16_t half = uint16_t(p[0]) | (uint16_t(p[1]) << 8);
        const unsigned exponent = (half >> 10) & 31;
        const unsigned mantissa = (half & 1023) + (exponent ? 1024 : 0);
        const int power = exponent ? int(exponent) - 28 : -27;
        for (unsigned group = 0; group < 8; ++group) {
            const uint8_t *q = p + 2 + group * 8;
            const uint32_t metadata = IQ2_LAYOUT_SOA ? 0 : u32le(q + 4);
            const unsigned sub = IQ2_LAYOUT_SOA ? p[66 + group] : metadata >> 28;
            const unsigned base = mantissa * (2 * sub + 1);
            const uint16_t v8 = exponent == 31 ? 0x7fc0 : positive_bf16(base * 8, power);
            const uint16_t v25 = exponent == 31 ? 0x7fc0 : positive_bf16(base * 25, power);
            const uint16_t v43 = exponent == 31 ? 0x7fc0 : positive_bf16(base * 43, power);
#if IQ2_USE_MASKS
            uint32_t mask8 = 0, mask25 = 0;
            uint32_t sign_bits = 0;
#endif
            for (unsigned lane = 0; lane < 4; ++lane) {
                const unsigned index = IQ2_LAYOUT_SOA ? p[2 + group * 4 + lane] : q[lane];
                const unsigned signs = IQ2_LAYOUT_SOA ? p[34 + group * 4 + lane]
                    : IQ2_SIGNS[(metadata >> (7 * lane)) & 127];
#if IQ2_USE_MASKS
                // Four bounded scalar uint16 lookups encode the entire group.
                // This replaces eight magnitudes by two bit masks per entry.
                const uint16_t masks = IQ2_MASKS[index];
                mask8 |= uint32_t(masks & 255) << (lane * 8);
                mask25 |= uint32_t(masks >> 8) << (lane * 8);
                sign_bits |= uint32_t(signs) << (lane * 8);
#else
                for (unsigned j = 0; j < 8; ++j) {
                    const unsigned magnitude = IQ2_GRID[index * 8 + j];
                    const uint16_t value = magnitude == 8 ? v8 : magnitude == 25 ? v25 : v43;
                    const unsigned negative = (half >> 15) ^ ((signs >> j) & 1);
                    output[block * 256 + group * 32 + lane * 8 + j] = value ^ (negative << 15);
                }
#endif
            }
#if IQ2_USE_MASKS
            if (half & 0x8000) sign_bits = ~sign_bits;
#if IQ2_VECTOR_AIE
            auto values = aie::select(v43, v25, aie::mask<32>::from_uint32(mask25));
            values = aie::select(values, v8, aie::mask<32>::from_uint32(mask8));
            const auto sign = aie::select(uint16_t(0), uint16_t(0x8000),
                                          aie::mask<32>::from_uint32(sign_bits));
            aie::store_v(output + block * 256 + group * 32, aie::bit_xor(values, sign));
#else
            // Host lane model of the same mask selections and sign XOR.
            for (unsigned j = 0; j < 32; ++j) {
                const uint16_t value = (mask8 >> j) & 1 ? v8 : (mask25 >> j) & 1 ? v25 : v43;
                output[block * 256 + group * 32 + j] = value ^ (((sign_bits >> j) & 1) << 15);
            }
#endif
#endif
        }
    }
}
