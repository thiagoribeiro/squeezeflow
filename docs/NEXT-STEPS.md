# Next steps after the whole GGUF model

Working document of 2026-12-05. Complements the
[consolidated state](STATE-2026-12-05.md) and the [plan](PLAN.md). Each step has
a goal, what to reuse, acceptance and the expected evidence. Nothing here is a
result: these are contracts to fulfil. Scripts marked "to create" do not exist
yet.

## Starting point

The approved route is the run
`artifacts/p4/full-model/run-20261205T190753.621602Z/`, consolidated in
[decision.json](../artifacts/p4/full-model/decision.json): eight tokens, 35
layers per traversal, sampled PSS of 1.48 GiB and 0.10 tok/s.

The bundle `artifacts/p4/full-model/bundle/` (library with SHA256
`5c830a286bb7…`) is the **functional control** for the next steps and must not
be overwritten. New builds go in their own directories, for example
`artifacts/p4/gemv-decode/`.

## What the current code does to generate one token

Checked in the sources, not only in the reports:

- `forward(int ids)` is rewritten in `src/iq2/full_engine.py` to call
  `prefill({ids})`. The new token goes through the prefill path.
- Each projection goes through `p4full::matrix()` in
  `src/compat/p4_full_overrides.hpp`:
  1. zeroes and fills input `A` with M rounded up to **512 rows**;
  2. `load_matrix()` unpacks the matrix on the NPU in batches of 4,096 blocks,
     with one host↔device synchronization per batch;
  3. each 256-value block is rearranged **on the CPU** (`place`, a 512-byte
     copy) into the GEMM layout;
  4. runs the SDK's BF16 M=512 GEMM.
- The head does 32 tiles of 8,192 rows per token. It therefore rereads the
  whole Q5_K `token_embd.weight` table, 262,144 × 1,056 bytes = **276,824,064
  bytes per token**, and runs 32 M=512 GEMMs.
- `server.log` has only markers and counters, no times. `result.json` records
  counts (2,475 projections, 17,840 unpacking batches), not times. **There is
  no profile**, and one cannot be built from the approved run.

## P4.0 — Profile of the current route

Goal: know where the time goes before changing decode.

- Add `std::chrono::steady_clock` measurements per category in
  `p4_full_overrides.hpp`:
  - unpacking batches (dispatch and synchronization);
  - `place` rearrangement on the CPU;
  - GEMM;
  - head;
  - the rest of prefill (attention, norms, KV).
- Emit the totals per traversal in the log and aggregate them per token in
  `scripts/p4_full_run.py`.
- Build in a new directory, preserving the control bundle.

| Acceptance | Evidence |
| --- | --- |
| Tokens equal to the approved run's with the same prompt; sum of categories consistent with the reported TTFT/decode | `run-*/result.json` with a time table per category |

Run by the user: `bash scripts/start-p4-full.sh`, or an equivalent profiling
mode (to create). The result sets the priorities of P4.1 and P6; no percentage
should be assumed before then.

## P4.1 — Fused single-token GEMV, in all formats

> **Status (2026-12-05): integrated.** Decode at 3.59 tok/s, PSS 1.63 GiB and a
> short answer equal to the control's. Long answers fall into repetition, also
> on the all-NPU route. Details and limits in [P4.1-results.md](P4.1-results.md).
>
> **Update:** P4.2 ([results](P4.2-results.md)): the repetition comes from
> IQ2_XXS, and llama.cpp on the CPU degenerates too. P4.3
> ([results](P4.3-results.md)): PSS 1.65 GiB against Q4NX's 5.77 GiB (+0.68 of
> swap). P4.4 ([results](P4.4-results.md)): the server starts without Q4NX
> weights. P6 ([results](P6-results.md)), then P7 ([results](P7-results.md))
> and P8 ([results](P8-results.md)) followed.

Goal: replace unpack → rearrange → M=512 GEMM with a GEMV that unpacks and
multiplies on the core itself, without expanding the matrix in DDR.

Lowest-risk integration: inside `matrix()`, when `effective == 1` (new token),
call the GEMV. Attention, KV, RoPE, norms and the embedding scales
(`sqrt(1536)` and `16`) stay on the current route. Rewriting the SDK's original
fused decode is left for later.

What exists and what is missing:

| Piece | Status |
| --- | --- |
| `IQ2GEMV` in `src/iq2/gemv_operator.py` and `gemv_tile.cc` | Fused, eight cores, K%256 and N%64; `unrolled66` variant chosen in `artifacts/p3/decode/fast-decision.json` |
| Taps in `src/iq2/gemv.py` | Accept only 66/68-byte IQ2 records |
| Q2_K (84 B), Q4_K (144 B), Q5_K (176 B) decoders | In `src/iq2/gguf_decode.cc`, today used only in the batch decoder |
| BF16 `per_layer_model_proj.weight` (1536 × 8960) | No GEMV consumer; `IQ2GEMV`'s expanded BF16 `mv` control is a starting point |
| GGML oracles | `src/iq2/gguf_reference.py` |
| Loading in the engine | The `register_xclbin` + `load_sequence` + fixed BO pattern, as `initialize()` does with `gguf_decode` |

Sub-steps:

1. Host GEMV references for Q2_K, Q4_K, Q5_K and BF16 against the oracles.
2. Generalize the taps and records of `IQ2GEMV`, or create one operator per
   format. Run isolated on the NPU with the real shapes from
   `artifacts/p4/full-model/matrix-selftest.json`.
3. Q5_K head through GEMV, keeping bounded tiles.
4. Wire into the engine and repeat the native self-tests before generation.

| Acceptance | Evidence |
| --- | --- |
| Each format with BF16 bits equal to the control (both zeros equivalent); tokens equal to the P4 route's with the same prompt, seed and GGUF; tok/s measured, with no minimum target | `artifacts/p4/gemv-decode/run-*/result.json` and `decision.json` |

Run by the user: `bash scripts/start-p4-gemv.sh` (to create).

## P4.2 — Complete answer and CPU reference

Goal: generate a whole answer (a short Python function) and check it against an
independent run of the **same GGUF**.

- No llama.cpp is installed on the machine, and `artifacts/upstream-sources/`
  holds only audited excerpts. The pinned commit `b9fcf77a…` already contains
  `src/models/gemma4.cpp`.
- Proposal: checkout of that commit in `upstream/` (outside Git) and a CPU
  build. This requires a download and a build, with the user's authorization.
- Greedy run, same prompt and context; generate until EOS.
- Compare tokens and logprobs position by position and record the
  divergences. Rounding differences (BF16 on the NPU against FP32 on the CPU)
  must be explained, without a wide tolerance to approve.
- Do not compare against the Q4NX checkpoint: it is a different quantization,
  as already decided in the consolidated state.

## P4.3 — Paired RAM and speed

Goal: the first RAM-savings percentage for the whole GGUF model.

- Same prompt, 2k context and output length; warmup and ten measurements per
  arm.
- Arms: Q4NX baseline, Q5_K embeddings and the whole GGUF with GEMV.
- The sampler in `scripts/p0_baseline.py` reads only `Rss`, `Pss` and `Swap`
  from `smaps_rollup`. Add `Pss_Anon` and `Pss_File`: with mmap, the GGUF's
  pages count in PSS and can grow with the context and the tokens used.

| Acceptance | Evidence |
| --- | --- |
| Paired table with peak PSS (anonymous and file), swap, TTFT and decode per arm | `artifacts/p4/paired/decision.json` (to create) |

## P4.4 — Decouple from the Q4NX checkpoint

The engine still receives the `Q4NX&` object in `load_weights` (rewritten in
`full_engine.py`), and `p4compact::Embedding::init_weights(Q4NX&, key)` in
`src/compat/p4_embedding.hpp` also accepts it. The frontend opens the header
and the catalog because the SDK API requires it.

- Audit what is still read from Q4NX and from the catalog/config.
- Acceptance: the server starts and generates without the Q4NX weight file.
  Tokenizer and config may keep coming from the catalog at this step.

## P5 — IQ3 and other variants

Only after P4.1 to P4.4. Pin an IQ3_S or IQ2_XS GGUF by commit, inventory it
with `scripts/p4_index_model.py`, add a decoder and GGML oracle and repeat the
same gates (host, isolated NPU, engine). MoE comes later.

## P6 — Optimization

Priorities set by the P4.0 profile. Candidates already visible in the code:

- the head reading the 276.8 MB Q5_K table on every token;
- the 36 MiB expanded workspace and the CPU rearrangement in prefill;
- one host↔device synchronization per batch of 4,096 blocks.

The goals of 20 tok/s and 70% of Q4NX decode apply to this phase and do not
block the earlier ones.

## Working rules

- The agent environment cannot access `/dev/accel/accel0`. Batch compilation
  and host tests (`.venv/bin/python -m unittest discover -s tests -v`) before
  asking the user for an NPU run.
- On failure, write inputs, weights and outputs to `run-*/diagnostic/`. Do not
  loosen tolerances to approve.
- Do not claim support, RAM savings or a speedup without measurement.
  Compilation alone is `compile_pass`.
