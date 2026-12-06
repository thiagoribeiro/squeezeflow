# P6 — GGUF decode optimization: NPU + CPU

Date: 2026-12-05. Starting point: P4.1, at 3.59 tok/s with a GEMV of ~244 ms
per token.

## Diagnosis

Diagnostic variants of `GGUFGEMV32`, for timing only (`diag` in
`src/iq2/gguf_gemv.py`): skip the decode, skip the MAC, or both, keeping the
same DMA traffic.

| Shape | Full | No decode | No MAC | Neither |
|---|---|---|---|---|
| IQ2_XXS 1536→12288 | 1,992 µs | 402 µs | 1,863 µs | 296 µs |
| Q2_K 6144→1536 | 4,047 µs | 332 µs | 3,955 µs | 289 µs |
| IQ2_XXS 1536→256 | 256 µs | 181 µs | 246 µs | 180 µs |

- ~80% of the kernel time is unpacking on the core.
- The MAC is cheap, and DMA plus dispatch cost ~0.18–0.3 ms per call.
- The sum of isolated time × calls per shape (~240 ms) matches the GEMV
  measured in the engine. Context switches stopped being the bottleneck after
  P4.1.

Breakdown of the IQ2 decoder (1536→12288):

| Part | Cost |
|---|---|
| Scalar lookups into the mask and sign tables | ~1,090 µs |
| Scales + metadata | ~520 µs |
| Vector selects + stores | ~230 µs |

## Changes

1. **`src/iq2/gguf_fast.cc` (`iq2_decode_fast`).**
   - The scales of the 8 groups come out as a vector:
     `(2·sub+1)·c` with c ∈ {8, 25, 43}, multiplied by |d|/8. The FP32 product
     is exact (≤22 significant bits), followed by a single RNE to BF16.
   - Signs are computed with SWAR parity, because
     `ksigns_iq2xs[i] == i | parity(i)<<7` (checked against the pinned table),
     instead of four table lookups.
   - Indices and metadata are read as 16-bit values.
2. **Unrolled loops**: `-fno-unroll-loops` was removed from the GEMV build.
3. **The 4 Q2_K `ffn_down` go to the CPU route**, together with K/V and the
   head. On the AIE they cost ~4 ms each.

## Verification

- `scripts/p41_kquant_exhaustive.py --fast-iq2`: **all 7,074,816 blocks** of
  the 241 IQ2_XXS tensors, bit-identical to the GGML oracle.
  - First version: `kquant-20261205T220044.094109Z`.
  - Final, unrolled version: `kquant-20261205T220345.872840Z`.
- Engine one-hot self-tests: 11 cases, 4 of them through the CPU route
  (`CPU_BASIS_CASE_PASS`).

## Changes, second round

4. **Two-pass lookups.** First all the table lookups of the 8 groups, which are
   independent; then the vector selects. The scheduler can overlap the
   latencies.
5. **Fused decode + MAC** (`gguf_gemv_iq2_fused` in `src/iq2/gguf_gemv.cc`,
   `GGUFGEMV32(fused=1)`).
   - Each pair of decoded groups (64 weights) goes straight into the
     accumulator; the BF16 weights never go through memory.
   - Keeps the accumulation order: 64 lanes, `mul` on the first 64-block, `mac`
     on the rest, FP32 state across K blocks and the same final `fold`.
6. **32-bit mask table** (`IQ2_MASKS32`, derived losslessly from the pinned
   grid in `gguf_gemv.py`): mask8 in the low half, mask25 in the high half.
   The four lookups per group combine in pairs.
7. **gate+up in one GEMV.**
   - Each layer's IQ2_XXS `ffn_gate`/`ffn_up` pairs are packed as one 2N-row
     matrix (`pairs` in `gemv.json`, extra `(K, 2N)` shapes, same image).
   - The gate call computes both halves. The up half is kept and returned on
     the next call, after checking with `memcmp` that the input is the same.
   - Prefill reads the original blocks through an alias.
   - Result: 242 → 207 dispatches per token.

## Verification, second round

- Decoder: all 7,074,816 IQ2_XXS blocks bit-identical to GGML
  (`kquant-20261205T222217.088794Z`).
- Fused kernel against separate decode and MAC: 9 tensors (the 7 IQ2_XXS
  shapes), 3 random activations at scales 0.1/1/10, **zero differing bits**
  (`artifacts/p4/gemv-decode/fused-vs-separate.json`).
- Engine self-tests (11 cases) and the same answer as the control.

## Result

| | P4.1 | Round 1 | Round 2 |
|---|---|---|---|
| IQ2_XXS 1536→12288, isolated | 1,992 µs | 1,510 µs | 1,101 µs |
| GEMV dispatches per token | 246 | 242 | 207 |
| GEMV per token (engine) | ~244 ms | ~165 ms | ~117 ms |
| Whole token | ~290 ms | ~220 ms | ~170 ms |
| Decode (17-token smoke test) | 3.59 tok/s | 4.86 tok/s | **6.08 tok/s** |
| Peak PSS | 1.63 GiB | 1.63 GiB | 1.60 GiB |

Runs: `run-20261205T220457.582595Z` (round 1) and
`run-20261205T222422.768817Z` (round 2), in
`artifacts/p4/gemv-decode/engine/`. Same output as the control in both.

## Third round: the prompt through the GEMV (TTFT)

8. **Prompt GEMV** (`GGUFGEMV32M`, `gguf_gemv_m` in `src/iq2/gguf_gemv.cc`,
   M=16).
   - Each weight tile is decoded once and multiplied by 16 activation rows.
   - For each (weight row, activation row) pair, the accumulation is the same
     as the single-token GEMV's: the prompt gives **the same bits** as
     processing token by token.
   - Uses two images (IQ2_XXS and BF16). The engine registers only the images
     of formats that go to the NPU: 4 GEMV images, within the 16-xclbin limit.
   - K/V and Q2_K still go row by row on the CPU.
   - To go back to the old route (batched decode + M=512 GEMM):
     `FLM_P6_PROMPT_GEMV=0`.
9. **Verification.** Prompt GEMV against single-token GEMV row by row:
   7 tensors (IQ2_XXS and BF16), M=8 and M=16, **zero differing bits**
   (`artifacts/p4/gemv-decode/prompt-gemv-M8.json`, `prompt-gemv-M16.json`).
   Cost of 16 rows on a 1536→12288 matrix: 2.45 ms, against 1.11 ms for one
   row.

| | Before | After |
|---|---|---|
| 46-token prefill | 4.93 s (9.3 tok/s) | **1.75 s (26 tok/s)** |
| 83-token prefill | — | 3.2–3.3 s (25 tok/s) |
| Decode (17-token smoke test) | 6.08 tok/s | 6.1–6.3 tok/s |

Runs: `run-20261205T223019.940947Z` (smoke),
`run-20261205T223234.071713Z` and `run-20261205T223354.750580Z` (96 and 128
tokens).

**Reference (P4.2) after the change.** With llama.cpp
(`artifacts/p4/reference/run-20261205T223531.571706Z`):
- argmax agreement under teacher forcing of 95.8–97.7%;
- the NPU token always in the reference's top 10;
- divergences with margins of 0.08–0.59, near-ties.

These are the same levels as before the prefill change.

Note: in the long runs, the second request decodes more slowly (4.4–4.6
against 5.5–5.6 tok/s). That is consistent with the thermal throttling seen in
P4.3.

## Fourth round: vector grid lookup

10. **`aie::parallel_lookup` in the IQ2 decoder** (`IQ2_VLUT=1`, the default,
    in `src/iq2/gguf_fast.cc`).
    - The block's 64 bytes of indices and metadata go into one vector.
    - The 32 indices become keys `2·idx` and `2·idx+1`. Four 16-wide fetches
      return the 256 bytes of the pinned grid, already in weight order. The
      table is `IQ2_GRID_LUT_AB/_CD` (`iq2_grid_lut()` in `gguf_gemv.py`), in
      the layout measured by the probe.
    - Each group's 8/25/43 masks come from vector comparisons (`aie::eq`),
      without scalar extraction.
    - Scales and signs stay scalar. A vector version of the scales (32-lane
      int32) gave the same bits but was slower: 1,191 µs against 966 µs. It
      was discarded.
    - `data_size` of the GEMV cores: from 4,096 to 12,288 bytes (the tables
      take 8 KiB).
    - The prompt GEMV (M=16) has no room for the tables. It compiles with
      `IQ2_VLUT=0` (scalar lookups), which is different code with the same
      bits.
11. **Verification.**
    - All 7,074,816 IQ2_XXS blocks equal to GGML
      (`kquant-20261205T230115.867716Z`).
    - Fused kernel against separate decode: 9/9 tensors with zero differing
      bits (`fused-vs-separate.json`).
    - Prompt GEMV (scalar) against single-token GEMV (vector): 7 tensors, zero
      differing bits (`prompt-gemv-M16.json`).
    - Engine self-tests: 11 cases, and the same answer as the control.

| | Round 3 | Round 4 |
|---|---|---|
| IQ2_XXS 1536→12288, isolated | 1,101 µs | 966 µs |
| GEMV per token (engine) | ~116 ms | ~106–120 ms |
| Decode (17-token smoke test) | 6.1–6.3 tok/s | **6.44–6.50 tok/s** |
| 46-token prefill | 1.75 s | 1.77–1.81 s |

Run: `run-20261205T230316.930334Z` (peak PSS 1,699,176 KiB).

Current split of one token (~165 ms): GEMV on the NPU ~106 ms (207 calls, of
which ~37 ms is fixed dispatch cost), Q5_K head on the CPU ~22 ms, K/V and Q2_K
`ffn_down` on the CPU ~25 ms, attention ~6 ms.

The head reads 277 MB per token (262,144 × 1,056 B), so it is memory-bandwidth
bound.

## Fifth round: CPU + NPU hybrid

Owner's idea: put the CPU to work alongside the NPU. Measurements on this
laptop (Ryzen AI 5 330: 4 Zen 5 cores with AVX-512, XDNA2):

- **On the NPU, each decode GEMV (one token) has a fixed dispatch cost.** With
  25% of the rows on the NPU, the 207 calls per token still take ~63 ms.
  For the prompt, with 16 tokens per call, the NPU wins comfortably.
- **The CPU does the model's whole IQ2_XXS GEMV (467 MB) in ~39 ms** with
  AVX-512 (isolated benchmark). The measured read bandwidth is 55–59 GB/s, so
  the kernel is bound by scalar computation (indices, signs, scales), not by
  memory.

Split adopted: **the NPU does the prompt and the CPU does decode.**

12. **IQ2_XXS, Q2_K, Q4_K and Q5_K dot products with AVX-512**
    (`src/compat/p6_kquant_avx512.hpp`, pinned grid in
    `src/compat/p6_iq2_grid.hpp`).
    - Same per-group formula as the previous CPU route, with vector FP32 sums.
    - The build already used `-ffast-math`, which allows reordering the sums.
    - The Q5_K head went from ~21 to ~11 ms.
13. **Row split** (`FLM_P6_NPU_FRAC`; default 0, i.e. decode on the CPU).
    - The NPU computes the prefix `[0, n_npu)`; the CPU the rest, in a
      persistent thread. There are partial NPU shapes for fractions from 1/8 to
      3/4.
    - The GEMV BO still holds all rows (`FLM_P6_BO_FULL=1`): the prompt uses the
      whole NPU, and CPU decode reads the BO itself. RAM is the same as before.
    - With `FLM_P6_BO_FULL=0`, the BO holds only the NPU rows, and the CPU
      reads the others straight from the GGUF mmap.
14. **`OMP_WAIT_POLICY=passive`** (set in `scripts/p41_run.py` and in the gguf
    arm of `p43_paired.py`).
    - With active waiting, the OpenMP teams of decode, K/V and the head spun,
      competing for the 8 hardware threads.
    - This change alone took the CPU route from 7 to 12 tok/s.
    - Tests with `GOMP_SPINCOUNT` were worse.
15. **K/V in parallel with Q** (`FLM_P6_OVERLAP`): a thread computes K/V on the
    CPU while the NPU computes Q. Only useful when Q is on the NPU. With decode
    on the CPU it stays off, since it would only compete for the same cores.
16. **No padding zeroing** (default; `FLM_P41_ZERO_PAD=1` zeroes again).
    - Before, each decode GEMV zeroed and synced the output buffer's 256
      padding rows: ~6 MB per call in `ffn_gate`.
    - Those rows are never read: the logprobs (token, logprob and top 5) were
      **bit-identical** at the 254 positions of the 128-token prompt
      (`run-20261205T235622.973082Z` against
      `run-20261205T235733.515201Z`).

**Verification.**
- Engine one-hot self-test (11 cases): goes through the CPU route on all rows,
  including the row split, and matches the fixtures bit for bit.
- llama.cpp reference (`artifacts/p4/reference/run-20261206T001032.616353Z`):
  - argmax agreement of 94.5–96.8%;
  - token always in the reference's top 10;
  - the same levels as the NPU route.

| | Round 4 (NPU) | Round 5 (NPU prompt, CPU decode) |
|---|---|---|
| Decode token | ~165 ms | **~75 ms** |
| ↳ IQ2 GEMV | ~106 ms (NPU) | ~47 ms (CPU) |
| ↳ Q5_K head | ~22 ms | ~11 ms |
| Decode, 17-token smoke test | 6.44–6.50 tok/s | **14.2–14.4 tok/s** |
| Decode, 96 and 128 tokens | 4.4–5.6 tok/s | 12.4–13.1 tok/s |
| 46-token prefill | 1.77 s | 1.61–1.69 s |
| Peak PSS | 1.70 GB | 1.71 GB |

Runs: `run-20261206T000537.119679Z` (smoke),
`run-20261206T000831.329552Z` and `run-20261206T000928.340000Z` (96 and 128
tokens).

Sweep of the NPU fraction in decode (same build, `passive`):

| `FLM_P6_NPU_FRAC` | Token | Decode |
|---|---|---|
| 1.0 | 141 ms | 7.6 tok/s |
| 0.25 | 107 ms | 10.1 tok/s |
| 0.125 | 97 ms | 11.1 tok/s |
| 0 | 90 ms | 12.0 tok/s |

These times predate removing the padding zeroing, which brought the token
from 90 to 75 ms.

**Discarded attempts.**
- **Q8_K activation + VNNI** (like llama.cpp): ~25% faster in the benchmark,
  but the one-hot self-test diverges by 1 ulp. The scale `d = 1/(-127/max)`
  does not reconstruct 1.0 exactly. The test was not loosened.
- Grid as a float table: same bits, same time.
- BF16 dot (`vdpbf16ps`): different bits, same time.
- Per-block vectorized signs and scales: same bits, 64 against 39 ms.
- CPU reading from the BO with active waiting: slow because of thread
  contention, not the BO; with `passive`, reading from the BO costs the same as
  reading from the mmap.

**Limits.**
- Decode no longer uses the NPU for the matrices. It still does the prompt,
  the SDK engine's operations (norms and elementwise) and
  `per_layer_model_proj` (BF16).
- Running all decode matrices on the NPU is still possible with
  `FLM_P6_NPU_FRAC=1`.
- Speed varies with the laptop's thermal state (±15% between consecutive
  runs).

## Sixth round: hybrid prefill and decode without the NPU

17. **Prompt GEMV on the CPU** (`kqavx::dot_rm<2,8>`): 2 weight rows × 8
    activation rows per step. Each weight group is decoded once and applied to
    the activations.
    - For each (weight, activation) pair, the operations are the same as the
      single-row dot: **same bits** (benchmark: 0 differences).
    - Benchmark with 16 tokens: 225 ms for all IQ2 tensors, against ~435 ms on
      the NPU.
18. **Split prompt** (`FLM_P6_PROMPT_NPU_FRAC`, default 0.375): the NPU
    computes the first rows and the CPU the rest, at the same time.

    | NPU fraction | 46-token prefill |
    |---|---|
    | 1.0 | 1.64–1.67 s |
    | 0.375 | 1.26–1.31 s |
    | 0.25 | 1.36 s |
    | 0 | 1.35–1.37 s |

    The NPU gains little here because of the fixed cost of each of the 726
    calls.
19. **Target attribute on the AVX-512 dot products** (`KQ_TARGET`, with F16C).
    - The engine is compiled without `-mf16c`, so GCC did not inline
      `half_to_float` (`target("f16c")`).
    - Each out-of-line call spilled the accumulators. The CPU prompt GEMV went
      from 1,857 to 1,107 ms.
20. **`per_layer_model_proj` (BF16) on the CPU in decode** (`kqavx::dot_bf16`).
    It was the last decode matrix on the NPU (2.8 ms per token).

**Verification.**
- Engine one-hot self-tests: pass, including the BF16 matrix on the CPU.
- llama.cpp reference (`artifacts/p4/reference/run-20261206T005248.544357Z`):
  - argmax agreement of 94.9–96.8%;
  - token always in the top 10;
  - same level as the previous rounds.

| | Round 5 | Round 6 |
|---|---|---|
| Decode, 17-token smoke test | 14.2–14.4 tok/s | **15.3–15.5 tok/s** |
| Decode, 96 and 128 tokens | 12.4–13.1 tok/s | 13.2–14.2 tok/s |
| 44–46-token prefill | 1.61–1.69 s | **1.32–1.35 s** |
| 83-token prefill | 3.03–3.07 s | 2.27–2.33 s |
| Peak PSS | 1.71 GB | 1.71 GB |

Runs: `run-20261206T004958.764135Z` (smoke),
`run-20261206T005055.019098Z` and `run-20261206T005150.512996Z` (96 and 128
tokens).

Decode token (~70 ms):

| Part | Time |
|---|---|
| IQ2 GEMV on the CPU | ~45 ms (the isolated benchmark gives 39) |
| Q5_K head | ~11 ms |
| Attention | ~5 ms |
| Engine operations | ~9 ms |

## Next steps

- **Q8_K activation with its own exact reference.** That would be GGML's dot
  (`ggml_vec_dot_iq2_xxs_q8_K`) in place of the BF16 one-hot fixture.
  - It would give ~25% on the CPU GEMV and llama.cpp's arithmetic.
  - It is a contract change and must be decided and recorded.
- **NPU decode with fewer dispatches:** one kernel per whole layer.
- **Q5_K head:** ~11 ms, against ~5 ms if it were bandwidth-bound.
