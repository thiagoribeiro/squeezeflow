// M=1 GEMV tile decoder for one GGUF matrix format. Prepended: pinned IQ2
// tables + vector decoder, gguf_decode.cc (gg_qk) and gemv_tile.cc (MAC).
// Each call turns eight rows of one K256 block into W[8][256] BF16 locally;
// no expanded weight leaves the core.
#ifndef GEMV_KIND
#error "GEMV_KIND must name the GGML type"
#endif

#ifndef GEMV_DIAG
#define GEMV_DIAG 0
#endif

extern "C" void gguf_gemv_decode(const uint8_t *q, uint16_t *w) {
#if GEMV_DIAG & 1
  return;
#endif
#ifndef GEMV_FAST_IQ2
#define GEMV_FAST_IQ2 1
#endif
#if GEMV_KIND == 16 && GEMV_FAST_IQ2
  iq2_decode_fast(q, w, 8);
#elif GEMV_KIND == 16
  iq2_decode(q, w);
  iq2_decode(q + 4 * 66, w + 1024);
#elif GEMV_KIND == 30
  for (unsigned i = 0; i < 2048; i += 32)
    aie::store_v(w + i, aie::load_v<32>(reinterpret_cast<const uint16_t *>(q) + i));
#else
  constexpr unsigned stride = GEMV_KIND == 10 ? 84 : GEMV_KIND == 12 ? 144 : 176;
  for (unsigned b = 0; b < 8; ++b) gg_qk(q + b * stride, w + b * 256, GEMV_KIND);
#endif
}

// Shape-independent core program: each A tile is 256 BF16 activations plus a
// header word pair (first, last K block). Every tile emits eight values; only
// the last K block's eight values are final, the host keeps those.
extern "C" void gguf_gemv_mac_hdr(const uint16_t *a_words, const uint16_t *w_words,
                                  float *state, uint16_t *c_words) {
  const int32_t first = a_words[256], last = a_words[257];
#if GEMV_DIAG & 2
  for (unsigned i = 0; i < 8; ++i) c_words[i] = 0;
  return;
#endif
  iq2_gemv_mac(a_words, w_words, state, c_words, first, last);
  if (!last)
    for (unsigned i = 0; i < 8; ++i) c_words[i] = 0;
}

#if GEMV_KIND == 16 && GEMV_FAST_IQ2
// Fused IQ2_XXS decode + MAC for one 8-row tile of one K256 block. Same lane
// accumulation as gguf_gemv_decode + iq2_gemv_mac (64-lane FP32 sums, mul on the
// first K chunk, mac on the rest, FP32 state between K blocks, same final
// fold), so the output bits are those of the separate path; the decoded
// weights never go through memory.
extern "C" void gguf_gemv_iq2_fused(const uint16_t *a_words, const uint8_t *q,
                                    float *state, uint16_t *c_words) {
  const int32_t first = a_words[256], last = a_words[257];
  const auto saved = aie::swap_rounding(aie::rounding_mode::conv_even);
  const auto *a = reinterpret_cast<const bfloat16 *>(a_words);
  for (unsigned row = 0; row < 8; ++row) {
    aie::accum<accfloat, 64> sum;
    if (!first) sum.from_vector(aie::load_v<64>(state + row * 64));
    aie::vector<uint16_t, 32> low;
    iq2_block(q + row * 66, [&](unsigned group, const aie::vector<uint16_t, 32> &v) {
      if (!(group & 1)) { low = v; return; }
      const auto w = aie::concat(low, v).template cast_to<bfloat16>();
      const auto av = aie::load_v<64>(a + (group - 1) * 32);
      if (first && group == 1) sum = aie::mul(w, av);
      else sum = aie::mac(sum, w, av);
    });
    aie::store_v(state + row * 64, sum.template to_vector<float>());
  }
  if (last) {
    auto *c = reinterpret_cast<bfloat16 *>(c_words);
    for (unsigned row = 0; row < 8; row += 4) {
      aie::accum<accfloat, 64> sums[4];
      for (unsigned j = 0; j < 4; ++j) sums[j].from_vector(aie::load_v<64>(state + (row + j) * 64));
      const auto packed = pack_rows4<64>(sums[0], sums[1], sums[2], sums[3]);
      const auto reduced = fold_rows<16>(packed.to_vector<float>());
      const auto output = aie::accum<accfloat, 16>(reduced).to_vector<bfloat16>();
      for (unsigned j = 0; j < 4; ++j) c[row + j] = output[j];
    }
  } else {
    for (unsigned i = 0; i < 8; ++i) c_words[i] = 0;
  }
  aie::set_rounding(saved);
}
#endif

#if defined(GEMV_M) && GEMV_M > 1
// Prompt GEMV: GEMV_M activation rows per A tile ([m][256] BF16, then the
// first/last header at word GEMV_M*256). Each 8-row weight tile is decoded
// once; for every (weight row, activation row) the accumulation is the M=1
// sequence (mul on the first 64-wide chunk, mac on the rest, FP32 state, same
// pack_rows4/fold_rows reduction), so each output equals the single-token GEMV.
// Output tile: [8 weight rows][GEMV_M].
extern "C" void gguf_gemv_m(const uint16_t *a_words, const uint8_t *q, float *state, uint16_t *c_words) {
  constexpr unsigned M = GEMV_M;
  const int32_t first = a_words[M * 256], last = a_words[M * 256 + 1];
  const auto saved = aie::swap_rounding(aie::rounding_mode::conv_even);
  const auto *a = reinterpret_cast<const bfloat16 *>(a_words);
  alignas(64) uint16_t w[256];
  for (unsigned row = 0; row < 8; ++row) {
#if GEMV_KIND == 16
    iq2_block(q + row * 66, [&](unsigned group, const aie::vector<uint16_t, 32> &v) { aie::store_v(w + group * 32, v); });
    const auto *wb = reinterpret_cast<const bfloat16 *>(w);
#elif GEMV_KIND == 30
    const auto *wb = reinterpret_cast<const bfloat16 *>(q + row * 512);
#else
#error "Prompt GEMV supports IQ2_XXS and BF16"
#endif
    for (unsigned m = 0; m < M; ++m) {
      const bfloat16 *am = a + m * 256;
      float *st = state + (row * M + m) * 64;
      aie::accum<accfloat, 64> sum;
      if (first) sum = aie::mul(aie::load_v<64>(wb), aie::load_v<64>(am));
      else sum = aie::mac(aie::accum<accfloat, 64>(aie::load_v<64>(st)), aie::load_v<64>(wb), aie::load_v<64>(am));
      for (unsigned k0 = 64; k0 < 256; k0 += 64)
        sum = aie::mac(sum, aie::load_v<64>(wb + k0), aie::load_v<64>(am + k0));
      aie::store_v(st, sum.template to_vector<float>());
    }
  }
  auto *c = reinterpret_cast<bfloat16 *>(c_words);
  if (last) {
    for (unsigned m = 0; m < M; ++m)
      for (unsigned row = 0; row < 8; row += 4) {
        aie::accum<accfloat, 64> sums[4];
        for (unsigned j = 0; j < 4; ++j) sums[j].from_vector(aie::load_v<64>(state + ((row + j) * M + m) * 64));
        const auto packed = pack_rows4<64>(sums[0], sums[1], sums[2], sums[3]);
        const auto reduced = fold_rows<16>(packed.to_vector<float>());
        const auto output = aie::accum<accfloat, 16>(reduced).to_vector<bfloat16>();
        for (unsigned j = 0; j < 4; ++j) c[(row + j) * M + m] = output[j];
      }
  } else {
    for (unsigned i = 0; i < 8 * M; ++i) c_words[i] = 0;
  }
  aie::set_rounding(saved);
}
#endif
