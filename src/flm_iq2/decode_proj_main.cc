//===- decode_proj_main.cc (P7) ---------------------------------*- C++ -*-===//
// FastFlowLM's projection step with GGUF blocks (iq2p.h) in place of q4nx.
// Same symbols, arguments and 5120-byte block as the SDK kernel.
//===----------------------------------------------------------------------===//
#include "decode_geometry.h"
#include "utils.h"
#include "iq2p.h"

constexpr int m = Q4NX_ROW_BLOCK_SIZE;
constexpr int k = Q4NX_COL_BLOCK_SIZE;
static_assert(m == 32 && k == 256, "iq2p blocks are 32 x 256");
struct iq2p_block { uint8_t bytes[iq2p::BLOCK]; };

extern "C" {
void proj_zero(float *acc) { zero_256<float, m>(acc); }

void proj_accumulate(iq2p_block *w, bf16 *x, float *acc, bf16 *sums, int row, int col) {
  (void)sums; (void)row; (void)col;
  iq2p::accumulate(w->bytes, x, acc);
}

// qkv: one block in two objects (src/flm_iq2/compact_layer.py)
void proj_accumulate2(iq2p_block *w0, iq2p_block *w1, bf16 *x, float *acc, bf16 *sums, int row, int col) {
  (void)sums; (void)row; (void)col;
  iq2p::accumulate2(w0->bytes, w1->bytes, x, acc);
}

void proj_store(bf16 *y, float *acc) { narrow_to_bf16<m>(y, acc); }

void proj_pack(bf16 *y, float *acc, bf16 *other, int packet_id) {
  *reinterpret_cast<uint32 *>(y + 14) = packet_id;
  narrow_to_bf16<m>(y + 16, acc);
  copy_vectorized<bf16, m>(y + 16 + m, other);
}
}
