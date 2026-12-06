# P7 — Results

Measured on 2026-12-06 on this laptop (Ryzen AI 5 330, XDNA2 NPU), with the GGUF
`Gemma-4-E2B-it-IQ2_XXS.gguf` (publisher SHA checked by the runner),
`temperature=0`, a context of 2048 and P4's collector (`p0_baseline`).

## Speed and memory

| Route | Decode (tok/s) | Prefill (tok/s) | Peak PSS | Evidence |
|---|---|---|---|---|
| llama.cpp CPU (`b9fcf77`, 6 threads) | 25.6–26.4 | 75–93 (6–10-token prompts) | — | `artifacts/p4/reference/run-20261206T005248.544357Z/llama-server.log` |
| P6 (NPU prompt, CPU decode) | 15.3–15.5 | 26–28 | — | `docs/P6-results.md` |
| Stock FLM (Q4NX, another checkpoint) | ~27.7 | — | 5.77 GiB | P0/P4.3 |
| **P7 v1** (5120-byte blocks) | **30.0** | 36.5 | 2.05 GiB | `artifacts/p7/engine/run-20261206T021744.588868Z` |
| **P7.1** (compact blocks) | **32.5** | **43.1** | **1.74 GiB** | `artifacts/p7/engine-compact/run-20261206T023619.729984Z` |

Notes on the table:

- P7.1 runs 128 tokens with the prompt "Explain in detail how a CPU cache
  works." P7 v1 uses P4's prompt, with a 17-token answer.
- **Time per token in P7.1** (median):
  - 22.9 ms in the 35 layers, in one runlist;
  - 8.0 ms in the Q5_K head on the CPU;
  - 0.04 ms in the embedding.
- **Layer weights in RAM** (IQ2P blobs): 1.23 GB in v1 and 0.89 GB in P7.1.
  This excludes the Q5_K embeddings, which stay in the GGUF mmap.
- **P7.1 PSS:** 1,123 MB of Shmem (NPU BOs), 373 MB anonymous and 329 MB of
  file pages (the GGUF's pages).

## Time of one layer on the NPU (µs, `run_iters`, context 100, real weights)

| Type (layers) | Stock Q4NX | P7 v1 | P7.1 |
|---|---|---|---|
| swa with Q2_K down (0–3) | 549 | 796 | 502 |
| swa (5–8, 10–13) | 546 | — | 497 |
| global (4, 9, 14) | 614 | 626 | 563 |
| swa_skip (15–33, except 19/24/29/34) | 798 | 759 | 660 |
| global_skip (19, 24, 29, 34) | 847 | 811 | 701 |

What the times show:

- **The layer is not compute-bound.** Without the IQ2 arithmetic, swa_skip
  measures 662 µs against 660 with it.
- By regression, each layer has **~300–400 µs of fixed cost** (attention,
  norms, design stages) and reads weights at a marginal ~110 GB/s.
- **P7.1's gain comes from moving fewer bytes:**
  - about −30% in o, up, gate and down;
  - Q2_K from 4 to 2 bits per code;
  - q in one object, and only k|v in two.

## Precision against llama.cpp (same GGUF)

Teacher-forced comparison (`scripts/p42_reference.py`): llama.cpp on the CPU
sees the same prefix as the NPU at every position.
Evidence: `artifacts/p4/reference/run-20261206T084146.803095Z/result.json`.

| Route | Positions | Same argmax | Logprob difference (median / p95) | NPU token outside llama.cpp's top 10 |
|---|---|---|---|---|
| P4.1 (fp32 GEMV, without the fused layer) | 95 | 96.8% | 0.036 / 0.28 | 0 |
| P7.1, request 0 | 128 | 98.4% | 0.039 / 0.25 | 0 |
| P7.1, request 1 | 128 | 96.1% | 0.025 / 0.35 | 0 |

- The argmax divergences happen where llama.cpp itself has a small margin
  between its top two tokens (0.12–0.58 nat).
- P7.1 agrees with llama.cpp as much as P4.1 did: the fused layer lost no
  measurable precision compared with the previous route.

## Limits

- **Rounding:** the NPU's fp32 accumulation does not reproduce the numpy model
  bit for bit in ~3% of additions. See "Verification" in `docs/P7.md`. Some
  layer outputs differ by 1–2 ulps, and more for values near zero.
- **Determinism:** the warmup and the sample diverge because the collector
  changes the system prompt on purpose (`Trial 0000` / `Trial 0001`).
  Repeating the same request (`start-p7.sh --repeat-first`) gives identical
  tokens and logprobs: `artifacts/p7/engine-compact/run-20261206T055215.621269Z`
  (`repeat_identical_to_trial_1: true`, 34.4 tok/s with 64 tokens).
- **RAM:** the IQ2P blocks use ~3.4 bits/weight (bit planes), not the GGUF's
  2.06. The layer's FIFO requires uniformly sized blocks, and pli_gate/pli_up
  are still in 16 KiB blocks.
- **Prefill:** goes one token at a time through the decode layer. It beats P6
  but stays below llama.cpp (batched GEMM).
- **Head on the CPU:** 6.3 ms in the microbenchmark and 8 ms inside the server.
  The read floor of the 277 MB table is 4.5 ms (61 GB/s).
- **Quality:** long answers repeat, as in P4.2. That is IQ2_XXS quality, and it
  happens in llama.cpp too.

## Possible next steps

1. Compact the pli_gate/pli_up blocks (16 KiB → 3.5 KiB per block), which
   removes ~43 MB/token (≈0.9 ms).
2. Batched prefill (M>1) in the fused layer: weights read once serve several
   tokens.
3. Head: a ~1.5 ms gap between the benchmark and the server (threads,
   frequency).
