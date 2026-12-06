// Appended to the pinned SDK projection kernels and validated unrolled66 GEMV.
// Scratch: 768B original group sums, 8192B IQ2 FP32 partials, 4096B W, 64B C.
extern "C" void proj_accumulate_mixed(const q4k_block_t *w, const bf16 *x,
                                       float *acc, uint8_t *scratch, int row, int col) {
  auto *sums = reinterpret_cast<bf16 *>(scratch);
  bf16 *group_sums = sums + col * (256 / 32);
  // K/V reuse the first Q round's group sums. Preserve this even for IQ2 Q.
  if (row == 0) group_sums_32<256>(group_sums, x);
  const auto *words = reinterpret_cast<const uint32_t *>(w);
  if (words[0] != 0x7fc17fc1u || words[1] != 0x51325149u) {
    q4nx_accumulate<32, 256>(w, x, acc, group_sums);
    return;
  }
  if (words[2] != 1 || words[3] != 16 || words[4] != 32 || words[5] != 256 ||
      words[6] != uint32_t(col) || words[7] != 6) {
    // Host validates headers before dispatch. A malformed device frame fails
    // numerical checks rather than being consumed as ordinary Q4NX.
    for (unsigned j = 0; j < 32; ++j) acc[j] = __builtin_nanf("");
    return;
  }
  const auto *q = reinterpret_cast<const uint8_t *>(w) + 32;
  auto *partials = reinterpret_cast<float *>(scratch + 768);
  auto *weights = reinterpret_cast<uint16_t *>(scratch + 8960);
  auto *out = reinterpret_cast<uint16_t *>(scratch + 13056);
  for (unsigned rb = 0; rb < 32; rb += 8) {
    iq2_gemv_decode(q + rb * 66, weights);
    iq2_gemv_mac(reinterpret_cast<const uint16_t *>(x), weights,
                 partials + rb * 64, out, col == 0, col == 5);
    if (col == 5) {
      // The SDK's unchanged store/packet functions narrow these exact BF16
      // values once more. That conversion preserves every BF16 output bit.
      for (unsigned j = 0; j < 8; ++j)
        acc[rb + j] = float(reinterpret_cast<const bfloat16 *>(out)[j]);
    }
  }
}
