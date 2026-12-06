// Scratch-bounded IQ2 projection tile: M=64, N=8, input A slices K=32.
// iq2_decode and its pinned codebooks are prepended by the source composer.
#include <aie_api/aie.hpp>
#include <stdint.h>

template <unsigned STRIDE>
static aie::vector<bfloat16, 64> iq2_load8x8(const bfloat16 *p) {
    aie::vector<bfloat16, 64> v;
    v.insert<8>(0, aie::load_v<8>(p));
    v.insert<8>(1, aie::load_v<8>(p + STRIDE));
    v.insert<8>(2, aie::load_v<8>(p + 2 * STRIDE));
    v.insert<8>(3, aie::load_v<8>(p + 3 * STRIDE));
    v.insert<8>(4, aie::load_v<8>(p + 4 * STRIDE));
    v.insert<8>(5, aie::load_v<8>(p + 5 * STRIDE));
    v.insert<8>(6, aie::load_v<8>(p + 6 * STRIDE));
    v.insert<8>(7, aie::load_v<8>(p + 7 * STRIDE));
    return v;
}

extern "C" void iq2_decode_n8(const uint8_t *packed, uint16_t *weights, bfp16ebs8 *blocked) {
    iq2_decode(packed, weights);
    iq2_decode(packed + 264, weights + 1024);
    const auto saved = aie::swap_rounding(aie::rounding_mode::floor);
    const auto *w = reinterpret_cast<const bfloat16 *>(weights);
    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> output(blocked);
    for (unsigned k8 = 0; k8 < 256; k8 += 8) {
        const aie::accum<accfloat, 64> values(iq2_load8x8<256>(w + k8));
        output << values.to_vector<bfp16ebs8>();
    }
    aie::set_rounding(saved);
}

extern "C" void iq2_mac64x8(const uint16_t *activation, const bfp16ebs8 *weights,
                             float *state, uint16_t *output,
                             int32_t k_offset, int32_t first, int32_t last) {
    const auto saved = aie::swap_rounding(aie::rounding_mode::floor);
    const auto *a = reinterpret_cast<const bfloat16 *>(activation);
    auto *c = reinterpret_cast<bfloat16 *>(output);
    for (unsigned row = 0; row < 64; row += 8) {
        aie::accum<accfloat, 64> acc = first ? aie::zeros<accfloat, 64>()
            : aie::accum<accfloat, 64>(aie::load_v<64>(state + row * 8));
        aie::block_vector_input_buffer_stream<bfp16ebs8, 64> b(weights);
        b.seek(k_offset / 8);
        for (unsigned k8 = 0; k8 < 32; k8 += 8) {
            const aie::accum<accfloat, 64> av(iq2_load8x8<32>(a + row * 32 + k8));
            acc = ::mac_8x8_8x8T(av.to_vector<bfp16ebs8>(), b.pop(), acc);
        }
        if (last) aie::store_v(c + row * 8, acc.to_vector<bfloat16>());
        else aie::store_v(state + row * 8, acc.to_vector<float>());
    }
    aie::set_rounding(saved);
}
