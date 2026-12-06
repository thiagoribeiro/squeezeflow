# P2 result — vector decoder and local consumption

Decision: **GO for an isolated projection in P3**, with GGML66 and the vector
variant as the basis. Decoder correctness, the isolated speedup and local tile
consumption passed on the Krackan NPU through HRX. Model integration, BFP16
packing and inference goals are still pending.

## Combined evidence

- `artifacts/p2/npu-20261204T094130.614693Z/result.json`: the 42 decoder
  cases passed bit for bit, including the real IQ2 tensor. The 16 benchmark
  configurations completed three rounds of ten measurements. That report's
  overall status is `failed` because the collector passed the arguments to the
  following consumer step in the wrong order.
- `artifacts/p2/npu-20261204T101058.089828Z/result.json`: after fixing the
  buffer binding, the ten streaming cases passed, in both layouts, with
  `stream_pass`, `hardware_dispatch: true` and the HRX runtime. The signature
  was checked before and after the timed calls, including the reset between
  sequences.
- The hashes of all `src/iq2/` sources match between these runs and the
  current files. The fix affected only the Python collector. The hash of the
  real fixture's 270,336 bytes also matches across the reports and the saved
  payload. The results can therefore be assessed together, preserving the
  original states of both runs.
- `artifacts/p2/host-reference.json`: 38,010,880 weights checked against
  GGML's original function, including 1,048,576 real weights. The project's 53
  tests passed. The structured decision is in `artifacts/p2/p2-decision.json`.

## Isolated decoder

Real tensor: `blk.0.attn_k.weight`, 1024 × 1024, 4,096 IQ2_XXS blocks. Values
below are medians of the three per-round medians. The time is the full HRX
dispatch, including submission/completion overhead; it does not subtract an
empty dispatch nor use an on-chip cycle counter.

| Variant | Layout | Dispatch | Rate |
| --- | --- | ---: | ---: |
| P1 scalar | GGML66 | 112.445 ms | 9.325 Mweights/s |
| Per-group computation | GGML66 | 17.582 ms | 59.640 Mweights/s |
| Vector | GGML66 | 2.963 ms | 353.853 Mweights/s |
| Vector | SoA74 | 2.770 ms | 378.579 Mweights/s |

The vector GGML66 variant was 37.95× faster than the scalar one for this
tensor in the same session. It is not a comparison with Q4NX, nor a FastFlowLM
tokens/s gain. There were three alternating rounds in one session, without
independent benchmark sessions or explicit frequency control.

SoA was about 7% faster in processing rate than GGML66, but takes 12.12% more
compressed bytes per block, before loader/runtime costs. For the next
projection, choosing GGML66 prioritizes keeping the weights compact and avoids
extra repacking. SoA remains available as a performance alternative; the choice
can be revisited after measuring a projection and total memory.

## Local streaming

The two Workers processed 4, 12, 256 and 4,096 synthetic blocks and the real
4,096-block tensor. All ten cases produced the expected uint32 signatures.
External output stayed at 32 bytes, while the sum of declared buffers came to
9,808 bytes for GGML66 and 9,872 for SoA74. Those totals include FIFOs and the
Workers' data reservations, but exclude the stack, code, pages and the
runtime's input buffers. The local BF16 FIFO has two 2 KiB tiles; there is no
BF16 intermediate in DDR on this diagnostic path.

On the real tensor, decoder plus consumer dispatch came to 3.756 ms for GGML66
and 3.741 ms for SoA74. The consumer adds checksum work and uses another core.
These times come from a later run; they do not demonstrate a speed advantage
for a fused projection.

The decoder's full comparison path wrote 2 MiB of BF16 for this tensor. The
diagnostic path uses only a 32-byte external output and reuses the local tiles.
The signature is not a lossless encoding nor, on its own, a proof of equality
of every element: full equality was proven in the decoder's independent tests.
Local consumption still has to be repeated with the projection's useful
operation.

## Entering P3

Replace the diagnostic consumer with a projection, starting from the format
contract and the numerical reference. The decoder's linear BF16 and the BFP16 of
FastFlowLM's current operators are distinct contracts. Then validate one
prefill and one decode projection, whose paths in the engine differ. The
roadmap is in [P3.md](P3.md).

P2 does not demonstrate a 35% reduction in model memory, retention of 70% of
Q4NX decode or the quality of an IQ2 model for coding. Those goals remain tied
to the integrated projection and the whole model.
