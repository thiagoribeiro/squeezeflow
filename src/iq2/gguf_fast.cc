// P6: IQ2_XXS decode with the per-group scales computed as one vector per block.
// Same bits as iq2_decode (kernel_grouped.cc): each magnitude is
// |d| * (2*sub+1) * c / 8 for c in {8, 25, 43}. |d|/8 has an 11-bit significand
// and (2*sub+1)*c <= 1333 has 11 bits, so the FP32 product is exact and a single
// RNE conversion to BF16 equals positive_bf16(). Signs and grid masks are the
// same selections as the vector decoder. Prepended: IQ2 tables/masks and
// gguf_kquant.cc (gguf_decode).
#if IQ2_VECTOR_AIE
static inline float iq2_abs_half_over8(unsigned h) {
  const unsigned e = (h >> 10) & 31, m = h & 1023;
  const uint32_t mant = e ? (m | 1024) : m;
  if (!mant) return 0.0f;
  const int power = e ? int(e) - 28 : -27;  // |half|/8 = mant * 2^power
  const unsigned msb = 31 - __builtin_clz(mant);
  const uint32_t bits = (uint32_t(power + int(msb) + 127) << 23) | ((mant << (23 - msb)) & 0x7fffff);
  float value;
  memcpy(&value, &bits, 4);
  return value;
}

// ksigns_iq2xs[i] == i | parity(i) << 7 (checked against the pinned table on the
// host). Four selectors at once: spread to bytes, then a per-byte parity fold.
static inline uint32_t iq2_sign_word(uint32_t meta) {
  const uint32_t s = (meta & 0x7f) | ((meta << 1) & 0x7f00) | ((meta << 2) & 0x7f0000) | ((meta << 3) & 0x7f000000);
  uint32_t t = s ^ (s >> 4);
  t ^= t >> 2;
  t ^= t >> 1;
  return s | ((t & 0x01010101u) << 7);
}

#ifndef IQ2_VLUT
#define IQ2_VLUT 1  // grid bytes via aie::parallel_lookup (0: scalar IQ2_MASKS32 lookups)
#endif
#ifndef FAST_DIAG
#define FAST_DIAG 0  // timing only: 1 skips scales, 2 skips masks/signs, 4 skips the store
#endif
// Decodes one 66-byte block and hands each 32-weight group (BF16 bits) to emit.
#if IQ2_VLUT
// Vector decoder (default). Loads the 64 index/meta bytes as one vector:
// - scales as in the scalar decoder ((2*sub+1)*c exact in int16, times |d|/8
//   exact in FP32, one RNE to BF16; a vector version was slower);
// - grid bytes by aie::parallel_lookup (keys 2*idx and 2*idx+1, 16 per fetch),
//   then the 8/25/43 selection masks by vector compares;
// - signs: SWAR parity of the 7-bit selectors, as in the scalar decoder.
template <class Emit>
static inline void iq2_block(const uint8_t *block, Emit &&emit) {
  alignas(64) int16_t k[32];
  alignas(64) uint16_t vals[32];  // 4*g + {0,1,2}: magnitudes for 8/25/43
  const uint16_t *p16 = reinterpret_cast<const uint16_t *>(block);
  const unsigned half = p16[0];
  uint32_t meta[8];
#pragma clang loop unroll(full)
  for (unsigned group = 0; group < 8; ++group) {
    meta[group] = uint32_t(p16[3 + group * 4]) | (uint32_t(p16[4 + group * 4]) << 16);
    const int s = 2 * int(meta[group] >> 28) + 1;
    reinterpret_cast<uint32_t *>(k)[group * 2] = uint32_t(uint16_t(s * 8)) | (uint32_t(uint16_t(s * 25)) << 16);
    reinterpret_cast<uint32_t *>(k)[group * 2 + 1] = uint32_t(uint16_t(s * 43));
  }
  if (FAST_DIAG & 1) {
  } else if (((half >> 10) & 31) == 31) {
    for (unsigned i = 0; i < 32; ++i) vals[i] = 0x7fc0;
  } else {
    const aie::vector<float, 32> kf = aie::to_float<float>(aie::load_v<32>(k));
    const auto product = aie::mul(kf, aie::broadcast<float, 32>(iq2_abs_half_over8(half & 0x7fff)));
    aie::store_v(reinterpret_cast<bfloat16 *>(vals), product.template to_vector<bfloat16>());
  }
  const aie::vector<uint8_t, 64> raw = aie::load_unaligned_v<64>(block + 2, 2);
  const aie::vector<uint32_t, 16> words = raw.template cast_to<uint32_t>();  // idx0, meta0, idx1, meta1, ...
  const uint32_t negate = (half & 0x8000) ? 0xffffffffu : 0u;
  using lut_t = aie::lut<4, int32_t, int32_t>;
  const lut_t table(512, (int32_t __aie_dm_resource_a *)IQ2_GRID_LUT_AB, (int32_t __aie_dm_resource_b *)IQ2_GRID_LUT_CD);
  aie::parallel_lookup<uint16_t, lut_t, aie::lut_oor_policy::truncate> lookup(table);
  const aie::vector<uint8_t, 32> idx = aie::filter_even(words, 1).template cast_to<uint8_t>();
  const aie::vector<uint16_t, 32> key = aie::upshift(aie::unpack(idx), 1);
  const auto [k0, k1] = aie::interleave_zip(key, aie::add(key, uint16_t(1)), 1);
  aie::vector<int32_t, 16> bytes[4];
  bytes[0] = lookup.fetch(k0.template extract<16>(0));
  bytes[1] = lookup.fetch(k0.template extract<16>(1));
  bytes[2] = lookup.fetch(k1.template extract<16>(0));
  bytes[3] = lookup.fetch(k1.template extract<16>(1));
  uint32_t sg[8];
#pragma clang loop unroll(full)
  for (unsigned group = 0; group < 8; ++group) sg[group] = iq2_sign_word(meta[group]) ^ negate;
#pragma clang loop unroll(full)
  for (unsigned group = 0; group < 8; ++group) {
    const aie::vector<uint8_t, 32> codes = bytes[group / 2].template cast_to<uint8_t>().template extract<32>(group & 1);
    auto values = aie::select(vals[group * 4 + 2], vals[group * 4 + 1], aie::eq(codes, uint8_t(25)));
    values = aie::select(values, vals[group * 4], aie::eq(codes, uint8_t(8)));
    const auto sign = aie::select(uint16_t(0), uint16_t(0x8000), aie::mask<32>::from_uint32(sg[group]));
    emit(group, aie::bit_xor(values, sign));
  }
}
#else
template <class Emit>
static inline void iq2_block(const uint8_t *block, Emit &&emit) {
  alignas(64) int16_t k[32];
  alignas(64) uint16_t vals[32];
  // Block starts are even (66-byte stride), so every field below is 16-bit aligned.
  const uint16_t *p16 = reinterpret_cast<const uint16_t *>(block);
  const unsigned half = p16[0];
  uint32_t index[8], meta[8];
  for (unsigned group = 0; group < 8; ++group) {
    const uint16_t *g = p16 + 1 + group * 4;
    index[group] = uint32_t(g[0]) | (uint32_t(g[1]) << 16);
    meta[group] = uint32_t(g[2]) | (uint32_t(g[3]) << 16);
    const int s = 2 * int(meta[group] >> 28) + 1;
    reinterpret_cast<uint32_t *>(k)[group * 2] = uint32_t(uint16_t(s * 8)) | (uint32_t(uint16_t(s * 25)) << 16);
    reinterpret_cast<uint32_t *>(k)[group * 2 + 1] = uint32_t(uint16_t(s * 43));
  }
  if (FAST_DIAG & 1) {
  } else if (((half >> 10) & 31) == 31) {
    for (unsigned i = 0; i < 32; ++i) vals[i] = 0x7fc0;
  } else {
    const aie::vector<float, 32> kf = aie::to_float<float>(aie::load_v<32>(k));
    const auto product = aie::mul(kf, aie::broadcast<float, 32>(iq2_abs_half_over8(half & 0x7fff)));
    aie::store_v(reinterpret_cast<bfloat16 *>(vals), product.template to_vector<bfloat16>());
  }
  const uint32_t negate = (half & 0x8000) ? 0xffffffffu : 0u;
  // Pass 1: all table lookups of the block, independent across groups so the
  // scheduler can overlap their latencies. Pass 2: vector selects.
  uint32_t m8[8], m25[8], sg[8];
#pragma clang loop unroll(full)
  for (unsigned group = 0; group < 8; ++group) {
    if (FAST_DIAG & 2) { m8[group] = m25[group] = sg[group] = 0; continue; }
    // IQ2_MASKS32: mask8 in bits 0..7, mask25 in bits 16..23. Pair lanes
    // (0,1) and (2,3), then split the halves.
    const uint32_t w = index[group];
    const uint32_t x01 = IQ2_MASKS32[w & 255] | (IQ2_MASKS32[(w >> 8) & 255] << 8);
    const uint32_t x23 = IQ2_MASKS32[(w >> 16) & 255] | (IQ2_MASKS32[w >> 24] << 8);
    m8[group] = (x01 & 0xffff) | (x23 << 16);
    m25[group] = (x01 >> 16) | (x23 & 0xffff0000u);
    sg[group] = iq2_sign_word(meta[group]) ^ negate;
  }
#pragma clang loop unroll(full)
  for (unsigned group = 0; group < 8; ++group) {
    auto values = aie::select(vals[group * 4 + 2], vals[group * 4 + 1], aie::mask<32>::from_uint32(m25[group]));
    values = aie::select(values, vals[group * 4], aie::mask<32>::from_uint32(m8[group]));
    const auto sign = aie::select(uint16_t(0), uint16_t(0x8000), aie::mask<32>::from_uint32(sg[group]));
    emit(group, aie::bit_xor(values, sign));
  }
}
#endif

extern "C" void iq2_decode_fast(const uint8_t *input, uint16_t *output, unsigned nblocks) {
  const auto saved = aie::swap_rounding(aie::rounding_mode::conv_even);
  for (unsigned block = 0; block < nblocks; ++block)
    iq2_block(input + block * 66, [&](unsigned group, const aie::vector<uint16_t, 32> &v) {
      if (!(FAST_DIAG & 4) || group == 0) aie::store_v(output + block * 256 + group * 32, v);
    });
  aie::set_rounding(saved);
}
#else
extern "C" void iq2_decode_fast(const uint8_t *input, uint16_t *output, unsigned nblocks) {
  for (unsigned b = 0; b < nblocks; b += 4) iq2_decode(input + b * 66, output + b * 256);
}
#endif

// Exhaustive-check entry with gguf_decode's record format (four 180-byte records).
extern "C" void gguf_decode_fast(const uint8_t *input, uint16_t *output) {
  if (input[0] == 16 && input[180] == 16 && input[360] == 16 && input[540] == 16) {
    alignas(32) uint8_t compact[264];
    for (unsigned b = 0; b < 4; ++b)
      for (unsigned j = 0; j < 66; ++j) compact[b * 66 + j] = input[b * 180 + 4 + j];
    iq2_decode_fast(compact, output, 4);
    return;
  }
  gguf_decode(input, output);
}
