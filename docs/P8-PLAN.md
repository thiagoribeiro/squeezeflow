# P8 — Plan: from parity to a clear NPU advantage

Starting point (P7.1, `docs/P7-results.md`): 32.5 tok/s decode and 43 tok/s
prefill. llama.cpp on the CPU does ~26 and 80–93 tok/s.

Time of one token in P7.1:

| Part | Time | Where it runs |
|---|---|---|
| Fixed cost of the 35 layers (attention, norms, stages) | ~12 ms | NPU |
| Reading the layer weights (0.89 GB) | ~11 ms | NPU |
| Head (277 MB Q5_K table) | ~8 ms | CPU, with the NPU idle |

Every gain figure below is an **estimate**, valid only once measured. The output
must stay identical: same tokens and logprobs as P7.1 for the same prompt, or
divergences recorded and explained.

## Evaluating the ideas

### 1. A leaner in-memory format that is easier to process (owner's idea)

- **For decode, it is worth it.** The layer is limited by memory reads: without
  the IQ2 arithmetic, swa_skip measures 662 µs against 660 with it. The NPU has
  idle compute, so a denser format that is more expensive to decode could come
  out faster.
- **Where the extra bytes are:**
  - IQ2P uses ~3.4 bits/weight: three bit planes per weight, so the NPU can
    decode with `select`.
  - The original IQ2_XXS uses 2.06 bits: an 8-bit grid index per 8 weights,
    plus the signs.
  - The layer weights would drop from 0.89 GB to ~0.5–0.6 GB, the size of the
    GGUF (0.49 GB).
- **Risk:** AIE2P has no vector *gather*. Looking up the 256-entry grid for 32
  rows at once could make the kernel compute-bound. The first step is to
  measure that on an isolated block.
- **Intermediate formats to test:**
  - **(a)** 8-bit grid index + signs, expanded on the core through a table;
  - **(b)** grid reduced to 2 planes + a correction;
  - **(c)** Q2_K/Q4_K are already close to their original size.
- **"Matrix math" (the AIE `mmul` units):** only helps with several activation
  rows at once (prefill, speculative verification). With one token at a time
  the operation is a GEMV, and the matrix unit gives no speedup. That part of
  the idea therefore goes into item 4.
- **Estimate:** −4 to −5 ms per token (~32 → ~38 tok/s), if the arithmetic
  stays hidden.

### 2. CPU and NPU at the same time (owner's idea)

- **The limit is the dependency chain.** Within a token everything is
  sequential: layers → head → next token → layers. The head needs the last
  layer's output, and the next token needs the head's argmax. So the head of
  token N cannot simply run alongside the layers of token N+1.
- **Where overlap does work:**
  - **(a) Splitting the head between CPU and NPU**, only if both together read
    memory faster than the CPU alone. They share the same DDR5 RAM, and the
    theoretical peak is not much higher than the 61 GB/s the CPU already
    reaches. Needs measuring (P8.0).
  - **(b) Speculative decoding**, the real way to use CPU and NPU in parallel:
    - the CPU drafts k likely tokens, for example by repeating passages of the
      text itself or of the prompt (*prompt lookup*);
    - the NPU checks all k at once;
    - since the layer is memory-bound, checking 4 tokens should cost little
      more than checking 1, because the weights are read only once;
    - at temperature 0 the output is **the same** as normal generation,
      provided the k-token layer gives the same bits as the 1-token layer;
    - IQ2_XXS answers repeat a lot, which favors drafting by repetition.
  - **(c) iGPU (Krackan's Radeon):** it is small and shares the same RAM. It
    remains an option for the head, at low priority.
- **Estimate for (b):** 1.3–2x on repetitive text and ~1x on new text. Depends
  on item 4 (the M>1 layer).

### 3. A faster head (analysis)

- The head runs in 8 ms in the server and 6.3 ms in the microbenchmark; the
  read floor is 4.5 ms.
- What to do:
  - pin threads and affinity;
  - avoid the extra softcap pass;
  - check the difference between the server and the benchmark.
- **Estimate:** −2 to −3 ms (~32 → ~36 tok/s). Cheap and low-risk.

### 4. A fused layer with M>1 tokens (analysis; the basis of 2b and of prefill)

- Weights read once serve k tokens. The matrix units come in here, as idea 1
  suggests.
- What it enables:
  - **Batched prefill:** today it goes one token at a time, at 43 tok/s.
    Batched, it could pass llama.cpp's 80–93 comfortably. The estimate only
    exists after measuring the layer's cost with M=4/8/16.
  - **Speculative verification** (2b).
- **Cost:** it is the largest change. Attention has to be causal inside the
  batch, the KV receives k positions and the sequences change. It needs the
  same arithmetic as the M=1 layer, so tokens and logprobs do not change.

### 5. Energy (analysis)

- The NPU's most likely advantage is using fewer watts per token, even at a
  similar speed.
- The `amdgpu power1_input` sensor (SoC power) can be read without root.
- Measure P7.1's J/token against llama.cpp with the same prompt.

## Proposed order (with gates)

| Step | What | Gate to proceed |
|---|---|---|
| **P8.0** Measurements (short) | Energy per token, P7.1 against llama.cpp. Memory bandwidth with CPU and NPU reading together (decides 2a). Cost of the stock layer with M>1, if the IRON design has a variant; otherwise, an estimate from the profile. | Numbers in `artifacts/p8/` |
| **P8.1** Head | Threads, affinity, softcap; compare the time in the server and in the benchmark. Head split CPU+NPU only if P8.0 shows higher combined bandwidth. | Same tokens and logprobs; −2 ms measured |
| **P8.2** Dense format (prototype) | IQ2_XXS block kernel at ~2.1–2.5 bits; block test against `pack.accumulate`; isolated timing. If it wins: whole layer, then the engine. | Correct block; layer faster than P7.1 |
| **P8.3** M>1 layer | A `DecodeLayer` variant for k tokens: causal attention within the batch, KV for k positions. Check against the M=1 layer position by position. | Same bits as M=1; cost(k)/cost(1) measured |
| **P8.4** Batched prefill | The engine uses the M=k layer for the prompt. | TTFT and prefill tok/s against llama.cpp |
| **P8.5** Speculative decoding | Repetition-based drafts on the CPU, M=k verification on the NPU, head for k positions in a single read. | Output identical to P7.1; tok/s measured on repetitive and new text |

- **Why this order:**
  - P8.0 and P8.1 are cheap and decide whether idea 2a is worth it.
  - P8.2 attacks decode directly and is independent of the rest.
  - P8.3 is the expensive basis of P8.4 and P8.5. It comes later because its
    cost is only known after the P8.0 measurements.
- **Realistic ceiling without speculation:** with P8.1 and P8.2, ~40–45 tok/s
  (~1.6x llama.cpp).
- **To go past 2x:** P8.5 is needed, or cutting the layer's ~12 ms of fixed
  cost, which means rewriting AMD's design. That is outside this plan.

## P8.0 results (2026-12-06)

Script: `scripts/p8_measure.py energy|concurrency` (+ `scripts/p8_bw.cc`).

### Energy per token (decode, same GGUF, prompt and system, greedy, 192 tokens)

Evidence: `artifacts/p8/energy/run-20261206T123039.690687Z/result.json`.

| | P7.1 (NPU + head on the CPU) | llama.cpp CPU (6 threads) |
|---|---|---|
| Decode (measured at the client) | 30.6 tok/s | 23.1 tok/s |
| Average SoC power (PPT) | 23.8 W | 34.9 W |
| **Energy per token** | **0.78 J** | 1.51 J |
| Above idle (~10.3 W) | 0.44 J | 1.07 J |

- The NPU uses **1.9x less energy per token**, or 2.4x less counting only what
  is above idle.
- PPT is the package power reported by the SMU, without DRAM. The two arms ran
  back to back with a 20 s pause (SoC at 44 °C at the start and 55 °C at the
  end).
- Decode measured at the client is lower than the server's (32.5 in P7.1)
  because it includes streaming. llama.cpp came in below P4.2's 25.6–26.4:
  this generation is longer (192 tokens).
- In the NPU arm, the 23.8 W include the head on the CPU (8 threads, ~25% of
  the time) and the CPU waiting for the NPU.

### CPU and NPU reading memory at the same time

Evidence: `artifacts/p8/concurrency/run-20261206T123519.818573Z/result.json`.

| | Value |
|---|---|
| CPU alone, 4 / 8 threads | 59.1 / 54.4 GB/s |
| NPU layers alone | 22.95 ms/token |
| NPU layers with the CPU reading on 4 threads | **28.47 ms/token (+24%)** |
| CPU during that decode | ~34 GB/s (its passes also compete with the head) |

- **RAM is a shared ceiling of ~60–65 GB/s.** With the CPU reading at the same
  time, the NPU slows down in the same proportion, and the two combined barely
  beat the CPU alone.
- **Idea 2a is rejected:** splitting the head between CPU and NPU gains no
  bandwidth.
- **The head on the NPU is also rejected, for precision.** IRON/FastFlowLM's
  `LMHead` narrows the products and logits to bf16 (error up to 1.4% of the
  largest logit) and uses an approximate `tanh` (error up to ~1.1 on the logit
  with softcap 30, according to the operator's README). The head stays on the
  CPU, exact in fp32.

### What this changes

The physical limit of decode is **bytes read per token ÷ ~60–65 GB/s**:

| Weight format | Bytes/token (layers + head) | Time floor | tok/s ceiling |
|---|---|---|---|
| Current IQ2P (3.4 bits) | 0.89 + 0.28 = 1.17 GB | ~18–19.5 ms | ~51–55 |
| GGUF density (~2.1 bits) | 0.49 + 0.28 = 0.77 GB | ~12–13 ms | ~77–83 |

- **The dense format (P8.2) is the biggest decode lever,** because it raises
  the physical ceiling by ~50%.
- Speculation (P8.5) multiplies on top of that: the same bytes serve k tokens.
- **llama.cpp is not memory-bound:** it reads the same 0.77 GB at ~20 GB/s.
  Its CPU is compute-bound, and that is where the NPU has the edge.
- **Cost of the M>1 layer:** IRON only has the decode layer with M=1;
  FastFlowLM's prefill uses other operators (`gemm`, `prefill_attn`). The cost
  can only be measured by building the variant (P8.3).
- **Revised order:** P8.1 (head, cheap) → P8.2 (dense format) → P8.3–P8.5.

## P8.1 results and the decisive P8.2 test (2026-12-06)

### Head on the CPU (P8.1)

Microbenchmark: Q5_K `token_embd` × bf16 with AVX-512 BF16, 262,144 rows.

- **4 and 8 threads give the same time** (6.9 / 6.8 ms). SMT does not help:
  the bottleneck is the vector ports of the 4 cores, not memory (the read
  floor is 4.5 ms).
- **A 23 ms pause before the head, simulating the server:** the time does not
  change; frequency and thread wake-up explain nothing.
- **The softcap `tanh` costs ~0.3 ms**, without `-ffast-math`.
- **Two rows per iteration** (independent accumulation chains): 8.5 ms, worse.
- **Vectorized scales:** −0.15 ms, within noise, and they would change the
  rounding of the offset term.
- **What remains:** the gap between the server (7.9 ms) and the benchmark
  (6.8 ms on a warm machine) looks thermal, or a SoC power-budget effect with
  the NPU active just before. There is no cheap gain here. It stays as is.

### How much compute the NPU has to spare (decides P8.2)

Layer time (`run_iters`, context 100), repeating the IQ2 kernel's work n times
per block (timing only):

| IQ2 kernel | swa_skip (15) | global_skip (19) |
|---|---|---|
| no arithmetic (P7.1) | 662 µs | — |
| 1x (P7.1) | 660 µs | 701 µs |
| 2x | 1,125 µs | 1,218 µs |
| 3x | 1,688 µs | 1,756 µs |

- Each extra pass costs ~470–560 µs.
- **At 1x, compute (~520 µs + base) and reading (~660 µs) are practically
  tied.**
- **Consequence:**
  - cutting only bytes does not speed things up, because compute becomes the
    limit;
  - cutting only compute does not either, because memory keeps limiting.
- **The table-lookup dense format (P8.2) is rejected as planned.** AIE2P's
  `aie::parallel_lookup` takes ~8–10 instructions per 32-lane lookup
  (conversion, `load_lut` ×2, shuffles), against today's 2 `select`s. The
  layer would be slower.
- **What cuts both at once:** using each decoded weight for several tokens.
  Decoding and reading are divided by k and only the MACs grow. That is the
  M>1 layer (P8.3).

### Speculation estimate (no NPU)

A *prompt lookup* simulation over 34 recorded greedy outputs (P7.1 and P4.1,
≥ 64 tokens), using only the generated text, not the prompt:

| Draft of up to K tokens | Tokens per verification (median, min–max) |
|---|---|
| K=2 | 1.60 (1.28–2.35) |
| K=4 | 1.78 (1.33–3.20) |
| K=8 | 1.94 (1.36–4.30) |

- The final gain is those tokens ÷ (cost of the M=K+1 layer ÷ cost at M=1).
- **The head also has to run K+1 times.** It is compute-bound on the CPU, but
  row decoding can be shared across the k vectors (estimate: ~2x the time for
  4 tokens).
- The measured outputs come almost entirely from the same 3 prompts and repeat
  a lot. Expect less on new text.

### Revised order

1. **Batched prefill through FastFlowLM's own prefill path:** IRON's
   dequantizing GEMM (`iron.operators.flm.gemm` + `prefill_attn`), swapping the
   Q4NX dequantization for IQ2P as in P7. It is the biggest certain gain (TTFT)
   and reuses AMD's design.
2. **M>1 decode layer + speculation:** expected gain ~1.2–1.6x on repetitive
   text. The layer's `design.py` has ~1,600 lines, and every stage (rms, rope,
   KV, attention, glu, pli) must accept M tokens. It is the plan's biggest
   risk.
3. **Fine-tuning the IQ2 kernel together with compact scales** (a in 4 bits, D
   in fp16: −8% of bytes): only pays if compute and bytes drop together.
   Expected gain ≤ 10%.

## Precision of AMD's prefill and the cost of M tokens (2026-12-06)

- **FastFlowLM/IRON's prefill GEMM (`ProjectionGEMM`) loses precision on
  AIE2P.**
  - `precision='medium'`, the one used by AMD's example and by P4: rounds A and
    B to bfp16ebs8, with 8 values sharing one exponent.
  - `'high'`: bf16 MACs, with partial sums rounded to bf16 at every K tile.
  - `'highest'`: refused by the operator.
  - Using this path for the prompt would change the KV cache and the answers.
    **It is rejected.** Batched prefill uses the decode kernel's exact
    arithmetic instead, with M tokens.
- **Cost of M tokens per weight read, inside the real layer** (`run_iters`,
  context 100; an IQ2 kernel that decodes each column once and accumulates M
  tokens; timing only):

| Layer | M=1 | M=4 | Ratio |
|---|---|---|---|
| swa_skip (15) | 651 µs | 801 µs | 1.23 |
| global_skip (19) | 704 µs | 949 µs | 1.35 |

- **M=8 with fully unrolled loops** overflows the core's program memory
  (≈1 KB too much). It needs a loop over m that is not unrolled.
- **Only the projections were multiplied;** rms, rope, attention and pli still
  handle 1 token. The full M>1 layer will cost more than this. Even so,
  **4 tokens for ~1.3–1.6x the cost of 1** give an estimated prefill of
  ~110–130 tok/s and speculation of ~1.1–1.4x.

## Status

- Exact hybrid prefill: done, 134–137 tok/s, no precision loss. See
  [P8-results.md](P8-results.md).
- Prompt-lookup speculation (verified through the hybrid path): done.
  - Copy: 53.8 tok/s against 32.5.
  - Edit: 39.3 against 32.0.
  - New text: neutral.
  - Precision against llama.cpp equal to the run without speculation.
  - See [P8-results.md](P8-results.md#prompt-lookup-speculative-decoding-p85).
- Next: make verification cheaper (a fused M>1 layer on the NPU) and the head.

## Rules

- P7.1 (`artifacts/p7/engine-compact`) and the P4 control are never
  overwritten. P8 writes to `artifacts/p8/`.
- No tolerance is loosened. The llama.cpp comparison
  (`scripts/p42_reference.py`) runs on every change that affects the
  arithmetic.
- Long benchmarks only at the end of each step, because of heat.
