//===- prefill_proj.cc (P8) -------------------------------------*- C++ -*-===//
// Prompt projections: one core takes one 32-row band of a layer projection,
// block by block (one IQ2P object per 256 columns), against P8_M tokens.
//
//   a      2*P8_M x 256 bf16: all tokens' activations of this column block.
//          Tokens come in groups of P8_G, alternating between the two cores of
//          a band: this core takes groups tok0/P8_G, tok0/P8_G + 2, ..., the
//          first `groups` of them (fewer when the call has fewer tokens).
//   w      one IQ2P block (iq2p.h): IQ2_XXS or Q2_K
//   state  P8_M x 32 fp32 accumulators, zeroed when k == 0
//   y      P8_M x 32 fp32: the band's outputs, written by p8_prefill_store
//
// Per token the arithmetic is iq2p::accumulate's (iq2p_m.h): the same bits
// as the fused decode layer's projection of that token, before its bf16 store.
//===----------------------------------------------------------------------===//
#include "iq2p_m.h"

#ifndef P8_M
#error "P8_M (tokens per call) must be defined"
#endif
#ifndef P8_G
#define P8_G 4
#endif
static_assert(P8_M % P8_G == 0, "tokens come in groups of P8_G");

extern "C" {

void p8_prefill_run(bfloat16 *a, uint8_t *w, float *state, int32_t k, int32_t tok0, int32_t groups) {
  if (k == 0) {
    const auto z = aie::zeros<float, 32>();
    for (int i = 0; i < P8_M; ++i) aie::store_v(state + 32 * i, z);
  }
#if P8_G == 1
  // Control: the fused decode layer's own per-token call (iq2p.h).
  for (int i = 0; i < groups; ++i) iq2p::accumulate(w, a + 256 * (tok0 + 2 * i), state + 32 * i);
  return;
#endif
  const bool iq2 = iq2p::tag(w) == 16;
  for (int i = 0; i < groups; ++i) {
    const bfloat16 *x[P8_G];
    float *c[P8_G];
    for (int g = 0; g < P8_G; ++g) {
      x[g] = a + 256 * (tok0 + 2 * P8_G * i + g);
      c[g] = state + 32 * (P8_G * i + g);
    }
    if (iq2) iq2p::acc_iq2_g<P8_G>(w, x, c);
    else iq2p::acc_q2k_g<P8_G>(w, x, c);
  }
}

void p8_prefill_store(float *state, float *y) {
  for (int i = 0; i < P8_M; ++i) aie::store_v(y + 32 * i, aie::load_v<32>(state + 32 * i));
}

}
