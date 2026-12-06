//===- iq2p.h (P7.1) --------------------------------------------*- C++ -*-===//
// GGUF blocks inside FastFlowLM's fused Gemma 4 decode layer, compact form.
//
// One block holds 32 output rows x 256 input columns, i.e. one GGUF
// super-block (QK_K = 256) of 32 rows, transcoded from IQ2_XXS, Q2_K or Q4_K
// without changing any weight. Lane r of every vector is row r. A block is
// one BLOCK-byte object, or two for the qkv projection (src/flm_iq2/compact_layer.py),
// with the tag (uint32) at byte TAG of its last object: 16 IQ2_XXS, 10 Q2_K, 12 Q4_K.
//
// One object:
//   IQ2_XXS [0, 3072)     8 records (32 columns each) of p8[32], p25[32], sg[32]
//                         uint32: word t = column t, bit r = row r; magnitude 8
//                         if p8, 25 if p25, else 43; sg negates
//           [3072, 3328)  a[j][r] uint8 = 2 * ls + 1 (sub-block scale)
//           [3328, 3456)  Dh[32], Dl[32] bf16
//   Q2_K    [0, 2048)     codes, 2 bit planes: per 16-column group g (128
//                         bytes) lo[16], hi[16] uint32, word t = column 16g + t,
//                         bit r = row r; code = lo + 2 * hi
//           [2048, 2560)  ab[g][r] uint8, g = 16-column group: a | b << 4
//           [2560, 2816)  Dh[32], Dl[32], Mh[32], Ml[32] bf16
// Two objects (qkv): IQ2_XXS and Q2_K blocks use the first object as above;
//   Q4_K    codes uint4, element col * 32 + r (low nibble first): columns
//           0 .. 223 fill the first object, 224 .. 255 the second's [0, 512)
//           second [512, 768) a[j][r], [768, 1024) b[j][r] (6-bit scale, min),
//           [1024, 1280) Dh, Dl, Mh, Ml
//   D = Dh + Dl exactly (d / 8 for IQ2_XXS, d for K-quants), M = Mh + Ml = -dmin.
//
// Weight = D * a * code + M * b (Q2_K: a, b of the 16-column group).
//
// Arithmetic, per block and lane (fp32 accumulation; every product is exact
// because both factors are bf16 with at most 8+8 significant bits):
//   for each 32-column record j (Q2_K: each 16-column half):
//     T = sum_t code[t] * x[t]                (fp32, in column order)
//     S = sum_t x[t]                          (K-quants only, same order)
//     Th = bf16_floor(T), Tl = bf16_floor(T - Th)
//     U = U + Th * a; U = U + Tl * a          (U starts at 0)
//     V = V + Sh * b; V = V + Sl * b          (K-quants only)
//   Uh = bf16_floor(U), Ul = bf16_floor(U - Uh), likewise V
//   c = c + Uh*Dh; c + Uh*Dl; c + Ul*Dh; c + Ul*Dl
//   K-quants: c + Vh*Mh; c + Vh*Ml; c + Vl*Mh; c + Vl*Ml
//===----------------------------------------------------------------------===//
#ifndef FLM_IQ2P_H
#define FLM_IQ2P_H

#include <aie_api/aie.hpp>
#include <stdint.h>
#include "aie_kernels/aie_kernel_utils.h"

namespace iq2p {

constexpr int BLOCK = 3584;
constexpr int TAG = 3580;
constexpr int IQ2_A = 3072, IQ2_D = 3328;
constexpr int Q2K_AB = 2048, Q2K_D = 2560;
constexpr int Q4K_SPLIT = 3584, Q4K_A = 512, Q4K_B = 768, Q4K_D = 1024;

using acc32 = aie::accum<accfloat, 32>;
using vbf = aie::vector<bfloat16, 32>;

static inline __attribute__((always_inline)) vbf u8v_to_bf16(aie::vector<uint8_t, 32> v) {
  aie::vector<int16_t, 32> w = aie::unpack(v).template cast_to<int16_t>();
  acc32 acc;
  acc.from_vector(aie::to_float<float>(w, 0));
  return acc.template to_vector<bfloat16>();
}

static inline __attribute__((always_inline)) vbf u8_to_bf16(const uint8_t *p) {
  return u8v_to_bf16(aie::load_v<32>(p));
}

// hi = floor_bf16(X), lo = floor_bf16(X - hi); X - hi is exact in fp32.
static inline __attribute__((always_inline)) void split(const acc32 &X, const vbf &one, vbf &hi, vbf &lo) {
  hi = X.template to_vector<bfloat16>();
  acc32 r = aie::msc(X, hi, one);
  lo = r.template to_vector<bfloat16>();
}

static inline __attribute__((always_inline)) acc32 finish(acc32 c, const acc32 &U, const vbf &one,
                                                          const bfloat16 *Dh, const bfloat16 *Dl) {
  vbf uh, ul;
  split(U, one, uh, ul);
  const vbf dh = aie::load_v<32>(Dh), dl = aie::load_v<32>(Dl);
  c = aie::mac(c, uh, dh);
  c = aie::mac(c, uh, dl);
  c = aie::mac(c, ul, dh);
  c = aie::mac(c, ul, dl);
  return c;
}

static __attribute__((noinline)) void acc_iq2(const uint8_t *__restrict blk, const bfloat16 *__restrict x,
                                             float *__restrict c) {
  const vbf one = aie::broadcast<bfloat16, 32>(bfloat16(1.0f));
  const bfloat16 *D = reinterpret_cast<const bfloat16 *>(blk + IQ2_D);
  acc32 acc;
  acc.from_vector(aie::load_v<32>(c));
  acc32 U = aie::zeros<accfloat, 32>();
  const aie::vector<uint16_t, 32> c8 = aie::broadcast<uint16_t, 32>(0x4100);
  const aie::vector<uint16_t, 32> c25 = aie::broadcast<uint16_t, 32>(0x41c8);
  const aie::vector<uint16_t, 32> c43 = aie::broadcast<uint16_t, 32>(0x422c);
  const aie::vector<uint16_t, 32> sbit = aie::broadcast<uint16_t, 32>(0x8000);
  const aie::vector<uint16_t, 32> zero = aie::zeros<uint16_t, 32>();
  AIE_LOOP_RANGE(8, 8)
  for (int j = 0; j < 8; ++j) {
    const uint32_t *p8 = reinterpret_cast<const uint32_t *>(blk + j * 384);
    const uint32_t *p25 = p8 + 32;
    const uint32_t *psg = p8 + 64;
    const vbf xb = aie::load_v<32>(x + j * 32);
    acc32 T;
#pragma clang loop unroll(full)
    for (int t = 0; t < 32; ++t) {
      auto v = aie::select(c43, c25, aie::mask<32>::from_uint32(p25[t]));
      v = aie::select(v, c8, aie::mask<32>::from_uint32(p8[t]));
      v = aie::bit_or(v, aie::select(zero, sbit, aie::mask<32>::from_uint32(psg[t])));
      const vbf w = v.template cast_to<bfloat16>();
      if (t == 0) T = aie::mul(w, xb.get(0));
      else T = aie::mac(T, w, xb.get(t));
    }
    const vbf a = u8_to_bf16(blk + IQ2_A + j * 32);
    vbf th, tl;
    split(T, one, th, tl);
    U = aie::mac(U, th, a);
    U = aie::mac(U, tl, a);
  }
  acc = finish(acc, U, one, D, D + 32);
  aie::store_v(c, acc.template to_vector<float>());
}

// Q4_K: 32 columns of uint4 codes (512 bytes) against the record's 32
// activations x (aligned). T and S accumulate in column order.
static __attribute__((noinline)) void q4_group(const uint8_t *__restrict codes, const bfloat16 *__restrict x,
                                              acc32 &T, acc32 &S) {
  const vbf one = aie::broadcast<bfloat16, 32>(bfloat16(1.0f));
  const vbf xb = aie::load_v<32>(x);
#pragma clang loop unroll(full)
  for (int q = 0; q < 8; ++q) {
    aie::vector<uint4, 128> cc = aie::load_v<128>(reinterpret_cast<const uint4 *>(codes + q * 64));
    aie::accum<accfloat, 128> wide;
    wide.from_vector(aie::to_float(cc, 0));
    aie::vector<bfloat16, 128> wb = wide.template to_vector<bfloat16>();
#pragma clang loop unroll(full)
    for (int u = 0; u < 4; ++u) {
      const int t = q * 4 + u;
      const vbf wt = wb.template extract<32>(u);
      const bfloat16 xt = xb.get(t);
      if (t == 0) { T = aie::mul(wt, xt); S = aie::mul(one, xt); }
      else { T = aie::mac(T, wt, xt); S = aie::mac(S, one, xt); }
    }
  }
}

// Q2_K: one 16-column group (lo[16], hi[16] planes) against activations
// x[first .. first + 15] of an aligned 32-activation record.
template <int first>
static inline __attribute__((always_inline)) void q2_group(const uint8_t *__restrict codes, const bfloat16 *__restrict x,
                                              acc32 &T, acc32 &S) {
  const vbf one = aie::broadcast<bfloat16, 32>(bfloat16(1.0f));
  const vbf xb = aie::load_v<32>(x);
  const uint32_t *lo = reinterpret_cast<const uint32_t *>(codes);
  const uint32_t *hi = lo + 16;
  const aie::vector<uint16_t, 32> c0 = aie::zeros<uint16_t, 32>();
  const aie::vector<uint16_t, 32> c1 = aie::broadcast<uint16_t, 32>(0x3f80);
  const aie::vector<uint16_t, 32> c2 = aie::broadcast<uint16_t, 32>(0x4000);
  const aie::vector<uint16_t, 32> c3 = aie::broadcast<uint16_t, 32>(0x4040);
#pragma clang loop unroll(full)
  for (int t = 0; t < 16; ++t) {
    const aie::mask<32> ml = aie::mask<32>::from_uint32(lo[t]);
    const auto v = aie::select(aie::select(c0, c1, ml), aie::select(c2, c3, ml), aie::mask<32>::from_uint32(hi[t]));
    const vbf wt = v.template cast_to<bfloat16>();
    const bfloat16 xt = xb.get(first + t);
    if (t == 0) { T = aie::mul(wt, xt); S = aie::mul(one, xt); }
    else { T = aie::mac(T, wt, xt); S = aie::mac(S, one, xt); }
  }
}

static inline __attribute__((always_inline)) void kq_step(acc32 &U, acc32 &V, const acc32 &T, const acc32 &S,
                                                         const vbf &a, const vbf &b, const vbf &one) {
  vbf th, tl, sh, sl;
  split(T, one, th, tl);
  split(S, one, sh, sl);
  U = aie::mac(U, th, a);
  U = aie::mac(U, tl, a);
  V = aie::mac(V, sh, b);
  V = aie::mac(V, sl, b);
}

static __attribute__((noinline)) void acc_q2k(const uint8_t *__restrict blk, const bfloat16 *__restrict x,
                                             float *__restrict c) {
  const vbf one = aie::broadcast<bfloat16, 32>(bfloat16(1.0f));
  const bfloat16 *D = reinterpret_cast<const bfloat16 *>(blk + Q2K_D);
  const aie::vector<uint8_t, 32> lo4 = aie::broadcast<uint8_t, 32>(15);
  acc32 acc;
  acc.from_vector(aie::load_v<32>(c));
  acc32 U = aie::zeros<accfloat, 32>();
  acc32 V = aie::zeros<accfloat, 32>();
  // record j: groups 2j (columns 0..15) and 2j + 1 (16..31) of x[32j ..]
  AIE_LOOP_RANGE(8, 8)
  for (int j = 0; j < 8; ++j) {
    acc32 T, S;
    q2_group<0>(blk + j * 256, x + j * 32, T, S);
    const aie::vector<uint8_t, 32> ab0 = aie::load_v<32>(blk + Q2K_AB + j * 64);
    kq_step(U, V, T, S, u8v_to_bf16(aie::bit_and(ab0, lo4)), u8v_to_bf16(aie::downshift(ab0, 4)), one);
    q2_group<16>(blk + j * 256 + 128, x + j * 32, T, S);
    const aie::vector<uint8_t, 32> ab1 = aie::load_v<32>(blk + Q2K_AB + j * 64 + 32);
    kq_step(U, V, T, S, u8v_to_bf16(aie::bit_and(ab1, lo4)), u8v_to_bf16(aie::downshift(ab1, 4)), one);
  }
  acc = finish(acc, U, one, D, D + 32);
  acc = finish(acc, V, one, D + 64, D + 96);
  aie::store_v(c, acc.template to_vector<float>());
}

static __attribute__((noinline)) void acc_q4k(const uint8_t *__restrict p0, const uint8_t *__restrict p1,
                                             const bfloat16 *__restrict x, float *__restrict c) {
  const vbf one = aie::broadcast<bfloat16, 32>(bfloat16(1.0f));
  const bfloat16 *D = reinterpret_cast<const bfloat16 *>(p1 + Q4K_D);
  acc32 acc;
  acc.from_vector(aie::load_v<32>(c));
  acc32 U = aie::zeros<accfloat, 32>();
  acc32 V = aie::zeros<accfloat, 32>();
  for (int g = 0; g < 8; ++g) {
    acc32 T, S;
    q4_group(g < 7 ? p0 + g * 512 : p1, x + g * 32, T, S);
    kq_step(U, V, T, S, u8_to_bf16(p1 + Q4K_A + g * 32), u8_to_bf16(p1 + Q4K_B + g * 32), one);
  }
  acc = finish(acc, U, one, D, D + 32);
  acc = finish(acc, V, one, D + 64, D + 96);
  aie::store_v(c, acc.template to_vector<float>());
}

static inline __attribute__((always_inline)) uint32_t tag(const uint8_t *last) {
  return *reinterpret_cast<const uint32_t *>(last + TAG);
}

// c[0:32] += W(block) * x[0:256], one-object block
static inline __attribute__((always_inline)) void accumulate(const uint8_t *__restrict blk, const bfloat16 *__restrict x,
                                                             float *__restrict c) {
  if (tag(blk) == 16) acc_iq2(blk, x, c);
  else acc_q2k(blk, x, c);
}

// c[0:32] += W(block) * x[0:256], two-object block (qkv)
static inline __attribute__((always_inline)) void accumulate2(const uint8_t *__restrict p0, const uint8_t *__restrict p1,
                                                              const bfloat16 *__restrict x, float *__restrict c) {
  const uint32_t kind = tag(p1);
  if (kind == 16) acc_iq2(p0, x, c);
  else if (kind == 10) acc_q2k(p0, x, c);
  else acc_q4k(p0, p1, x, c);
}

} // namespace iq2p

#endif
