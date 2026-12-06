// IQ2_XXS -> BF16/RNE correctness kernel. Codebook declarations are prepended.
// Four blocks per call: original 264 bytes or soa74-v1 296 bytes, 2048 bytes out.
#include <stdint.h>

static uint32_t u32le(const uint8_t *p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) |
           (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

static uint16_t represented_bf16(uint16_t half, unsigned sub, unsigned magnitude,
                                 unsigned negative) {
    const uint32_t exponent = (half >> 10) & 31;
    const uint32_t mantissa = (half & 1023) + (exponent ? 1024 : 0);
    const uint32_t sign = ((half >> 15) ^ negative) << 31;
    if (exponent == 31) return uint16_t((sign >> 16) | 0x7fc0);
    // d * (2*sub+1)/8 * magnitude is an exact integer times a power of two.
    // The product has at most 22 significant bits: its float32 value is exact.
    const uint32_t product = mantissa * (2 * sub + 1) * magnitude;
    uint32_t bits = sign;
    if (product) {
        uint32_t remaining = product;
        unsigned msb = 0;
        while (remaining > 1) { remaining >>= 1; ++msb; }
        const int power = exponent ? int(exponent) - 28 : -27;
        bits |= uint32_t(power + int(msb) + 127) << 23;
        bits |= (product << (23 - msb)) & 0x7fffff;
    }
    return uint16_t((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

extern "C" void iq2_decode(const uint8_t *input, uint16_t *output) {
    for (unsigned block = 0; block < 4; ++block) {
        const uint8_t *p = input + block * (IQ2_LAYOUT_SOA ? 74 : 66);
        const uint16_t d = uint16_t(p[0]) | (uint16_t(p[1]) << 8);
        for (unsigned group = 0; group < 8; ++group) {
            const uint8_t *q = p + 2 + group * 8;
            const uint32_t metadata = IQ2_LAYOUT_SOA ? 0 : u32le(q + 4);
            const unsigned sub = IQ2_LAYOUT_SOA ? p[66 + group] : metadata >> 28;
            for (unsigned lane = 0; lane < 4; ++lane) {
                const unsigned index = IQ2_LAYOUT_SOA ? p[2 + group * 4 + lane] : q[lane];
                const unsigned signs = IQ2_LAYOUT_SOA ? p[34 + group * 4 + lane]
                    : IQ2_SIGNS[(metadata >> (7 * lane)) & 127];
                for (unsigned j = 0; j < 8; ++j) {
                    output[block * 256 + group * 32 + lane * 8 + j] = represented_bf16(
                        d, sub, IQ2_GRID[index * 8 + j], (signs >> j) & 1);
                }
            }
        }
    }
}
