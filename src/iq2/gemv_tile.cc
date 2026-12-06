// IQ2 decoder and pinned tables are prepended. No expanded W leaves the core.
#include <aie_api/aie.hpp>
#include <aie_kernels/common/row_sums.h>
#include <stdint.h>

#ifndef IQ2_BLOCK_BYTES
#define IQ2_BLOCK_BYTES 66
#endif

extern "C" void iq2_gemv_decode(const uint8_t *q, uint16_t *w) {
  iq2_decode(q, w);
  iq2_decode(q + 4 * IQ2_BLOCK_BYTES, w + 1024);
}

// Diagnostic controls preserve FIFO traffic; these are not projections.
extern "C" void iq2_gemv_zero_output(uint16_t *c) {
  for (unsigned i = 0; i < 8; ++i) c[i] = 0;
}

extern "C" void iq2_gemv_zero_weights(uint16_t *w) {
  for (unsigned i = 0; i < 2048; i += 32)
    aie::store_v(w + i, aie::zeros<uint16_t, 32>());
}

// Same lane accumulation/reduction as the SDK's row-major mv(vec_size=64),
// retaining FP32 partial sums across K256 tiles instead of storing BF16 tiles.
extern "C" void iq2_gemv_mac(const uint16_t *a_words, const uint16_t *w_words,
                              float *state, uint16_t *c_words, int32_t first, int32_t last) {
  const auto saved = aie::swap_rounding(aie::rounding_mode::conv_even);
  const auto *a = reinterpret_cast<const bfloat16 *>(a_words);
  const auto *w = reinterpret_cast<const bfloat16 *>(w_words);
  auto *c = reinterpret_cast<bfloat16 *>(c_words);
  for (unsigned row = 0; row < 8; row += 4) {
    aie::accum<accfloat, 64> sums[4];
    unsigned start = 0;
    if (first) {
      const auto av = aie::load_v<64>(a);
      for (unsigned j = 0; j < 4; ++j)
        sums[j] = aie::mul(aie::load_v<64>(w + (row + j) * 256), av);
      start = 64;
    } else {
      for (unsigned j = 0; j < 4; ++j)
        sums[j].from_vector(aie::load_v<64>(state + (row + j) * 64));
    }
    for (unsigned k0 = start; k0 < 256; k0 += 64) {
      const auto av = aie::load_v<64>(a + k0);
      for (unsigned j = 0; j < 4; ++j)
        sums[j] = aie::mac(sums[j], aie::load_v<64>(w + (row + j) * 256 + k0), av);
    }
    if (last) {
      const auto packed = pack_rows4<64>(sums[0], sums[1], sums[2], sums[3]);
      const auto reduced = fold_rows<16>(packed.to_vector<float>());
      const auto output = aie::accum<accfloat, 16>(reduced).to_vector<bfloat16>();
      for (unsigned j = 0; j < 4; ++j) c[row + j] = output[j];
    } else {
      for (unsigned j = 0; j < 4; ++j)
        aie::store_v(state + (row + j) * 64, sums[j].to_vector<float>());
    }
  }
  aie::set_rounding(saved);
}
