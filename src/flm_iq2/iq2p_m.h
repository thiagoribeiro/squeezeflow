//===- iq2p_m.h (P8) --------------------------------------------*- C++ -*-===//
// IQ2P blocks (iq2p.h, one-object form: IQ2_XXS or Q2_K) against several
// tokens at once: each column of codes is decoded once and multiplied by G
// tokens' activations. For every token the operations, their order and their
// rounding are those of iq2p::acc_iq2 / iq2p::acc_q2k on that token alone, so
// each token's result has the same bits as the single-token kernel.
//===----------------------------------------------------------------------===//
#ifndef FLM_IQ2P_M_H
#define FLM_IQ2P_M_H

#include "iq2p.h"

namespace iq2p {

// c[g][0:32] += W(block) * x[g][0:256] for g < G (x[g], c[g] aligned).
template <int G>
static __attribute__((noinline)) void acc_iq2_g(const uint8_t *__restrict blk, const bfloat16 *const *x,
                                               float *const *c) {
  const vbf one = aie::broadcast<bfloat16, 32>(bfloat16(1.0f));
  const bfloat16 *D = reinterpret_cast<const bfloat16 *>(blk + IQ2_D);
  acc32 U[G];
#pragma clang loop unroll(full)
  for (int g = 0; g < G; ++g) U[g] = aie::zeros<accfloat, 32>();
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
    vbf xb[G];
#pragma clang loop unroll(full)
    for (int g = 0; g < G; ++g) xb[g] = aie::load_v<32>(x[g] + j * 32);
    acc32 T[G];
#pragma clang loop unroll(full)
    for (int t = 0; t < 32; ++t) {
      auto v = aie::select(c43, c25, aie::mask<32>::from_uint32(p25[t]));
      v = aie::select(v, c8, aie::mask<32>::from_uint32(p8[t]));
      v = aie::bit_or(v, aie::select(zero, sbit, aie::mask<32>::from_uint32(psg[t])));
      const vbf w = v.template cast_to<bfloat16>();
#pragma clang loop unroll(full)
      for (int g = 0; g < G; ++g) {
        if (t == 0) T[g] = aie::mul(w, xb[g].get(0));
        else T[g] = aie::mac(T[g], w, xb[g].get(t));
      }
    }
    const vbf a = u8_to_bf16(blk + IQ2_A + j * 32);
#pragma clang loop unroll(full)
    for (int g = 0; g < G; ++g) {
      vbf th, tl;
      split(T[g], one, th, tl);
      U[g] = aie::mac(U[g], th, a);
      U[g] = aie::mac(U[g], tl, a);
    }
  }
#pragma clang loop unroll(full)
  for (int g = 0; g < G; ++g) {
    acc32 acc;
    acc.from_vector(aie::load_v<32>(c[g]));
    acc = finish(acc, U[g], one, D, D + 32);
    aie::store_v(c[g], acc.template to_vector<float>());
  }
}

// Q2_K: q2_group of iq2p.h with the column decode shared by G tokens.
template <int first, int G>
static inline __attribute__((always_inline)) void q2_group_g(const uint8_t *__restrict codes, const vbf *xb,
                                                            acc32 *T, acc32 *S) {
  const vbf one = aie::broadcast<bfloat16, 32>(bfloat16(1.0f));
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
#pragma clang loop unroll(full)
    for (int g = 0; g < G; ++g) {
      const bfloat16 xt = xb[g].get(first + t);
      if (t == 0) { T[g] = aie::mul(wt, xt); S[g] = aie::mul(one, xt); }
      else { T[g] = aie::mac(T[g], wt, xt); S[g] = aie::mac(S[g], one, xt); }
    }
  }
}

template <int G>
static __attribute__((noinline)) void acc_q2k_g(const uint8_t *__restrict blk, const bfloat16 *const *x,
                                               float *const *c) {
  const vbf one = aie::broadcast<bfloat16, 32>(bfloat16(1.0f));
  const bfloat16 *D = reinterpret_cast<const bfloat16 *>(blk + Q2K_D);
  const aie::vector<uint8_t, 32> lo4 = aie::broadcast<uint8_t, 32>(15);
  acc32 U[G], V[G];
#pragma clang loop unroll(full)
  for (int g = 0; g < G; ++g) { U[g] = aie::zeros<accfloat, 32>(); V[g] = aie::zeros<accfloat, 32>(); }
  AIE_LOOP_RANGE(8, 8)
  for (int j = 0; j < 8; ++j) {
    vbf xb[G];
#pragma clang loop unroll(full)
    for (int g = 0; g < G; ++g) xb[g] = aie::load_v<32>(x[g] + j * 32);
    acc32 T[G], S[G];
    q2_group_g<0, G>(blk + j * 256, xb, T, S);
    const aie::vector<uint8_t, 32> ab0 = aie::load_v<32>(blk + Q2K_AB + j * 64);
    const vbf a0 = u8v_to_bf16(aie::bit_and(ab0, lo4)), b0 = u8v_to_bf16(aie::downshift(ab0, 4));
#pragma clang loop unroll(full)
    for (int g = 0; g < G; ++g) kq_step(U[g], V[g], T[g], S[g], a0, b0, one);
    q2_group_g<16, G>(blk + j * 256 + 128, xb, T, S);
    const aie::vector<uint8_t, 32> ab1 = aie::load_v<32>(blk + Q2K_AB + j * 64 + 32);
    const vbf a1 = u8v_to_bf16(aie::bit_and(ab1, lo4)), b1 = u8v_to_bf16(aie::downshift(ab1, 4));
#pragma clang loop unroll(full)
    for (int g = 0; g < G; ++g) kq_step(U[g], V[g], T[g], S[g], a1, b1, one);
  }
#pragma clang loop unroll(full)
  for (int g = 0; g < G; ++g) {
    acc32 acc;
    acc.from_vector(aie::load_v<32>(c[g]));
    acc = finish(acc, U[g], one, D, D + 32);
    acc = finish(acc, V[g], one, D + 64, D + 96);
    aie::store_v(c[g], acc.template to_vector<float>());
  }
}

} // namespace iq2p

#endif // FLM_IQ2P_M_H
