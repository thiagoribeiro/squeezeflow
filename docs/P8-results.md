# P8 — Results: exact hybrid prefill

Date: 2026-12-06. Plan and P8.0 measurements: [P8-PLAN.md](P8-PLAN.md).

## What was done

The prompt used to go through the 35 fused layers **one token at a time** (P7.1,
~43 tok/s). It now goes through in **chunks of 16 tokens**:

- **NPU: the four large projections of each layer** (q, o, up_gate and down),
  with the `PrefillProj` operator (`src/flm_iq2/prefill_proj.py` +
  `prefill_proj.cc` + `iq2p_m.h`).
  - 32 cores (8 columns × 4). Each IQ2P block is decoded once and accumulated
    for 4 tokens at a time in registers.
  - The weights are read **from the decode layer's own buffers**, so there is
    no extra copy in RAM. FLM's original `x` buffer already shows that a BO from
    one xclbin can be used by another xclbin's app.
  - A single `prefill.xclbin`: the core program (`main.pdi`) is identical
    across the 16 shapes. There is one instruction sequence per (layer type,
    projection).
- **CPU: everything else, in fp32, with bf16 values at the same points as
  iron's `reference.py`**:
  - norms and RoPE;
  - K/V from the GGUF (Q2_K/Q4_K, P6's AVX-512 dot products);
  - causal attention with an exact softmax;
  - GLU;
  - the per-layer input (BF16 `pli_down` from the blob; IQ2_XXS
    `inp_gate`/`proj` from the GGUF);
  - the layer scale.
- The chunk's K/V rows are written into the engine's caches, in the decode
  layer's layout. Decode continues from them unchanged.
- `FLM_P8_PREFILL=0` switches back to P7.1's path in the same library.
  `FLM_P8_DEBUG=1` prints per-layer statistics.

Build: `scripts/build-p8-engine.py` → `artifacts/p8/engine/`. It reuses P7.1's
xclbin, sequences and blobs read-only.
Run: `bash scripts/start-p8.sh [--tokens N] [--prompt TEXT] [--token-by-token]`.

## Exactness of the M-token kernel

Check: `scripts/p8_prefill_check.py`, on real blobs with 16 random tokens.

- The same operator compiled with `G=1` calls `iq2p::accumulate`, the decode
  layer's own call, one token at a time.
- In all 6 cases the M-token kernel is **bit-identical** to it: IQ2_XXS and
  Q2_K; q, o, up_gate and down.
- The differences against the numpy model are exactly those the decode kernel
  already has (fp32 MAC rounding, documented in P7).

Evidence: `artifacts/p8/prefill-check/run-20261206T132851.698235Z/`.

| Projection (16 tokens) | NPU time |
|---|---|
| up_gate swa_skip (24576×1536) | 1.04 ms |
| down Q2_K (1536×6144) | 0.94 ms |
| q global (4096×1536) | 0.19 ms |
| o (1536×2048) | 0.11 ms |

## Measured in the engine

A 72-token prompt and 48 generated tokens, same library:

| | P8 hybrid | P7.1 (token by token) |
|---|---|---|
| Prefill | **134.6 tok/s** (TTFT 0.54 s) | 43.3 tok/s (TTFT 1.67 s) |
| Decode | 33.5 tok/s | 32.5 tok/s |
| 48 generated tokens | identical to P7.1's | — |
| Logprob vs P7.1 | median 0.0045, max 0.26 | — |

Prefill breakdown (72 tokens, 527 ms):

- NPU: 381 ms over 700 calls;
- CPU: 138 ms, of which pli 78, K/V 26 and attention 13.

The llama.cpp CPU reference prefills at ~80–93 tok/s.

Evidence: `artifacts/p8/engine/run-20261206T135001.258715Z` (hybrid) and
`run-20261206T135044.051425Z` (token by token). On P4's short prompt
(46 tokens) prefill runs at 137 tok/s (`run-20261206T134856.024972Z`).

## Precision against llama.cpp (teacher forcing, same GGUF)

| Run | Argmax agreement | Median \|Δ logprob\| |
|---|---|---|
| P8 hybrid, trial 0 / 1 | 89.6% / 93.8% | 0.040 / 0.008 |
| P7.1 token by token, trial 0 / 1 | 87.5% / 95.8% | 0.048 / 0.020 |

No NPU token fell outside the reference's top 10. The divergences happen where
the reference's margin is small (0.06–1.9). The hybrid prefill loses no
precision compared with the token-by-token path.

Evidence: `artifacts/p4/reference/run-20261206T161141.998905Z/result.json`.

## Limits

- The CPU stages use fp32 with round-to-nearest-even bf16. The fused layer uses
  the AIE approximations (fast rsqrt, exp table, attention in bfp16). That is
  why the prompt's KV is not bit-identical to the token-by-token path's; the
  measured difference is in the tables above.
- NPU time dominates the prefill (72%):
  - there are 4 calls per layer × 35, each with its own synchronization;
  - the Q2_K down projection is compute-bound (4.4 GB/s).
  - A runlist per chunk and a leaner Q2_K kernel are the next gains.
- Decode without speculation did not change: it is still ~33 tok/s.
  Speculation is covered in the next section.

## Prompt-lookup speculative decoding (P8.5)

### How it works

The server still calls `forward(token)` one token at a time. Everything happens
inside the engine (`src/compat/p8_overrides.hpp`, `p8::forward`):

1. **Draft, on the CPU.** If the tokens seen so far (prompt and output) end
   with an n-gram of 5 to 8 tokens that appeared before, the tokens that
   followed it become the draft.
2. **Verify, in a single pass.** The current token and the draft go through
   the hybrid prefill path together. The K/V rows of every position go into the
   cache, and each position's final state is kept.
3. **Accept.** If the server picks the drafted token, the next `forward()`
   returns the kept state and runs only the head, skipping the layers.
4. **Drop.** If it picks another token, the pending positions are dropped. The
   cache rows the draft overwrote get their previous contents back, and decode
   continues through the fused layers.

The output is always the server's choice (greedy over the logits). Speculation
only decides which logits are already computed.

### Gate and cost

- **A verify is expensive.** With up to 8 tokens: ~69 ms, of which NPU 49 and
  CPU 19. With 16 tokens: ~111 ms. One decode step costs ~23 ms of layers.
- **The gate:**
  - **n-gram:** at least 5 tokens; after a verify that did not pay off (fewer
    than 3 accepted), only 8;
  - **cooldown:** grows after each bad verify (8, 16, 32… tokens);
  - **draft size:** up to 7 tokens, or up to 15 right after a verify that was
    accepted in full (text being copied).
- **Tuning:**
  - the variables `FLM_P8_SPEC_NGRAM`, `FLM_P8_SPEC_MIN_DRAFT`,
    `FLM_P8_SPEC_MAX_DRAFT` and `FLM_P8_SPEC_COOLDOWN`;
  - `FLM_P8_SPEC=0` (or `--no-spec`) turns speculation off.
- **Verifying up to 8 tokens costs half of 16 positions.**
  - `PrefillProj` gained a runtime parameter (`groups`): how many groups of 4
    tokens each core computes.
  - The groups now alternate between the two cores of each band.
  - With up to 8 tokens, each core does 1 group:

| Projection | 16 positions | First 8 tokens only |
|---|---|---|
| up_gate | 1,039 µs | 545 µs |
| down | 950 µs | 488 µs |

  - The core program is the same; there is one extra sequence per shape
    (`p8_*_half.bin`).
  - The result is still bit-identical to the decode kernel in all 6 cases
    (`artifacts/p8/prefill-check/run-20261206T191422.983602Z`).
- **CPU overlapped with the NPU.**
  - While the NPU computes q, the CPU computes K/V.
  - While it computes o, the CPU computes `pli_down`.
  - Prefill went up to **141–143 tok/s**, with logprobs identical to before
    (difference 0.0).

### Measured (at most 128 tokens, 2 measured requests per arm, alternating with and without speculation)

| Prompt | With speculation | Without speculation | Accepted / drafted |
|---|---|---|---|
| Copy a function | **53.8 tok/s** | 32.5 tok/s | 165 / 201 |
| Add type hints to a function | **39.3 tok/s** | 32.0 tok/s | 258 / 300 |
| New text ("why is the sky blue") | 31.4 tok/s | 31.6 tok/s | 15 / 56 |

- llama.cpp on the CPU decodes at ~26 tok/s.
- On text that reuses the prompt, the NPU reaches **~2x llama.cpp**. On new
  text speculation rarely fires, and the result matches the run without it.
- When copying, the tokens are identical with and without speculation.
- When editing and on new text, a few tokens change. The verified logits come
  from the hybrid path, whose CPU stages use different arithmetic, and that
  flips tokens where the margin is small.

**Precision against llama.cpp** (teacher forcing, same GGUF, 3 trials per arm;
`artifacts/p4/reference/run-20261206T194031.582038Z`):

| Prompt | Argmax agreement, without / with | Median \|Δ logprob\|, without / with |
|---|---|---|
| Copy | 100% / 100% | 0.001–0.002 / 0.001–0.002 |
| Edit | 97.8% / 99.0% | 0.001–0.007 / 0.004–0.005 |
| New text | 94.5% / 93.1% | 0.026–0.062 / 0.042–0.068 |

- No token fell outside the reference's top 10.
- Speculation **loses no precision**: the differences are within the variation
  between prompts.

**Evidence** in `artifacts/p8/engine/`:

| Prompt | With speculation | Without speculation |
|---|---|---|
| Copy | `run-20261206T192519.686126Z` | `run-20261206T192606.907135Z` |
| Edit | `run-20261206T192656.032092Z` | `run-20261206T192755.012242Z` |
| New text | `run-20261206T192848.865752Z` | `run-20261206T192938.986553Z` |

The final version reproduces the same tokens: `run-20261206T194921.076771Z` and
`run-20261206T195004.746273Z`.

**A note on comparisons.** The collector puts `Trial NNNN` in each request's
system prompt. Each request therefore has a different prompt, and outputs vary
between requests within one run. Comparisons are only valid at the same trial
index.

### Limits

- **The gain depends on the text.** It comes from copying or reusing passages
  of the prompt or of the output itself. On new text, speculation is close to
  neutral.
- **A verify still costs ~3 decode steps.** The weight comes from:
  - the 140 NPU calls per chunk (~19 ms of dispatch alone);
  - the CPU stages between them.
  A fused M>1 decode layer, with everything on the NPU, would make this
  cheaper. It is the largest remaining piece of work.
- **The head (~8 ms on the CPU) runs for every token,** accepted ones
  included. When copying at 53 tok/s it is already ~40% of the time.
