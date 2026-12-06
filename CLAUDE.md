# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this project is

An experiment to run GGUF IQ2/IQ3-quantized LLMs inside **FastFlowLM** on an AMD XDNA2 NPU (Krackan/NPU2, Ryzen AI 5 330, 16 GiB RAM), keeping weights compressed in RAM and dequantizing blocks on the NPU. Operators are written with **IRON** (`aie.iron`) via `fastflow-sdk==0.1.0`; IRON is a tool, not the goal. Target model: `san27079/Gemma-4-E2B-it-GGUF`, file `Gemma-4-E2B-it-IQ2_XXS.gguf`, pinned commit `b4cb0ba1…` (see `toolchain-lock.json`).

User priority: first a functional integration that preserves compressed weights and demonstrates RAM savings during inference; performance later (20 tok/s is a future goal, not a gate).

Everything in the repository is in **English**: README, docs, the site (`site/`), comments and commit messages (the user chats in Portuguese; replies to them stay in Portuguese). `docs/STATE-2026-12-05.md` is the consolidated current state, findings and next steps — read it before resuming work. `docs/PLAN.md` has the phase plan and gates.

## Phases and naming

Work is organized in phases P0 → P1 → P2 → P3 (+ sub-steps) → P3.5 → P4. Files are prefixed by phase:
- `scripts/start-pN-*.sh` — user-facing entrypoints; each just `cd`s to the repo and runs `.venv/bin/python scripts/pN_*.py "$@"`.
- `scripts/pN_*_reference.py` — host-only reference checks; `scripts/pN_*_npu.py` / `*_run.py` — NPU execution; `scripts/build-pN-*.py` — compile/package FastFlowLM extensions (no hardware execution).
- `docs/PN.md` (contract/plan) and `docs/PN-results.md` (outcome/decision).
- Evidence goes to `artifacts/pN/.../run-<UTC timestamp>/result.json`, consolidated into `*decision.json` files.

Active work (P4 full model): `scripts/start-p4-full.sh`, `scripts/build-p4-full.py`, `scripts/p4_full_run.py`, `tests/test_p4_full.py`. Next steps, with acceptance criteria, are in `docs/NEXT-STEPS.md` (P4.0 profiling first, then a GEMV single-token decode path consuming all GGUF formats (IQ2_XXS, Q2_K, Q4_K, Q5_K); the existing IQ2-only GEMV is in `src/iq2/gemv_operator.py` / `gemv_tile.cc`). Preserve the approved bundle at `artifacts/p4/full-model/bundle/` as a control — don't overwrite it when changing code.

P4.1 is integrated (see `docs/P4.1-results.md`):
- Build and run: `scripts/build-p41-gemv.py` → `artifacts/p4/gemv-decode/engine/`, then `scripts/p41_run.py [--tokens N] [--prompt TEXT]`.
- Engine overrides: `src/compat/p41_full_overrides.hpp`; GEMV operator: `src/iq2/gguf_gemv.py` / `gguf_gemv.cc` / `gguf_kquant.cc`.
- Single-token K/V, attention and the Q5_K head run on the CPU because NPU xclbin context switches cost ~2.8 ms each. Env switches: `FLM_P41_NPU_KV`, `FLM_P41_NPU_HEAD`, `FLM_P41_ATTN=npu|check`.
- The NPU agent session can now reach `/dev/accel/accel0`.
- Long answers degenerate into repetition; P4.2 (`scripts/p42_reference.py`, llama.cpp `b9fcf77` in `upstream/llama.cpp`) showed the CPU reference does too: this is IQ2_XXS quality, not an integration bug.
- P4.3 `scripts/p43_paired.py`, P4.4 `scripts/p44_prepare_model.py` + `P4_MODEL_ROOT` (keep `flm_version=1.0.13` in the stub config, or FLM deletes the stubs and downloads 5.7 GB).
- P6: `src/iq2/gguf_fast.cc` is the bit-exact fast IQ2 decoder used by the GEMV; verify changes with `scripts/p41_kquant_exhaustive.py --fast-iq2` (all blocks). `GGUFGEMV32(diag=...)` builds timing-only variants.
- P6 prompt GEMV: `GGUFGEMV32M` / `gguf_gemv_m` (M=16 rows per dispatch, bit-identical to per-row GEMV) replaces the M=512 prefill GEMM in the P4.1 engine; disable with `FLM_P6_PROMPT_GEMV=0`. gate/up IQ2 pairs run as one 2N GEMV (`spec['pairs']`). Status and numbers: `docs/P6-results.md`. P6 hybrid (default): prompt GEMV on the NPU, decode GEMV rows on the CPU (AVX-512, `src/compat/p6_kquant_avx512.hpp`) reading the same packed BO; `FLM_P6_NPU_FRAC=1` puts decode back on the NPU. Run the server with `OMP_WAIT_POLICY=passive` (set by `p41_run.py`), otherwise competing OpenMP teams spin and decode drops ~40%. Prompt GEMV is split NPU/CPU (`FLM_P6_PROMPT_NPU_FRAC`, default 0.375; CPU part `kqavx::dot_rm<2,8>`, bit-identical to the single-row dot). AVX-512 dot functions need `KQ_TARGET` (F16C) or `half_to_float` is not inlined (engine has no `-mf16c`).

P7 (current fastest route, see `docs/P7.md` / `docs/P7-results.md`): decode through FastFlowLM's fused `DecodeLayer` (one NPU dispatch per layer, 35 per token in one runlist) with a kernel overlay reading GGUF blocks transcoded losslessly (IQ2P): 32.5 tok/s decode vs ~26 for llama.cpp CPU.
- Build/run: `scripts/build-p7-engine.py` → `artifacts/p7/engine-compact/` + `artifacts/p7/weights-compact/blk.NN.iq2p`; `bash scripts/start-p7.sh [--tokens N] [--prompt TEXT]`. Engine: `src/flm_iq2/engine.py` + `src/compat/p7_overrides.hpp` (prompt tokens go one at a time through the same layers; Q5_K head on CPU via AVX-512 BF16). P7 v1 (5120-byte blocks) is preserved in `artifacts/p7/engine`; current sources only build P7.1.
- Kernel: `src/flm_iq2/iq2p.h` (+ `decode_proj_main.cc`, `decode_bf16_proj_helper.cc`); Python model of its exact arithmetic: `src/flm_iq2/pack.py`; compact block layout: `src/flm_iq2/compact.py`; in-process patch of iron's layer design (3584-byte objects, k|v two objects per block): `src/flm_iq2/compact_layer.py` (call `apply()` before building a `DecodeLayer`).
- The IRON object cache keys kernels by source path + flags, not content: always go through `src/flm_iq2/overlay.py` (content-addressed `artifacts/p7/aie_kernels-<digest>`) and set `NPU_CACHE_HOME=overlay.cache_home()` **before importing `aie`** (importing `flm_iq2.pack` imports `aie`). Editing a kernel in place otherwise silently reuses a stale build.
- P8 plan and P8.0 measurements: `docs/P8-PLAN.md`; `scripts/p8_measure.py energy|concurrency` (SoC power from amdgpu hwmon `PPT`, no root). CPU and NPU share a ~60–65 GB/s DRAM ceiling (a CPU read load slows the NPU layers ~24%), so splitting work between them adds no bandwidth; fewer bytes per token is the lever. Don't move the head to iron's `LMHead`: it narrows to bf16 and approximates tanh (lossy).
- Exactness limit: AIE2P fp32 MAC accumulation isn't RNE in ~3% of adds (`block_test.MacTest`); 2–6% of per-block fp32 accumulators differ from `pack.accumulate` (mostly 1 ulp). Layer outputs are checked against iron's numpy reference with `q4_matvec` swapped for the IQ2P model; divergences are recorded, not tolerated away.

## Commands

Always use the project venv (`.venv/bin/python`); do not use the globally installed `/usr/bin/flm` or `~/.config/flm` models.

```bash
# Full host test suite (no NPU needed)
.venv/bin/python -m unittest discover -s tests -v
# Single test file / test
.venv/bin/python -m unittest tests.test_p4_full -v
.venv/bin/python -m unittest tests.test_p4_full.FullGGUFTests.<test_name>

# Rebuild the current full-GGUF extension (CMake/Cargo, 2 jobs, cache reused)
.venv/bin/python scripts/build-p4-full.py
# Run the full-model smoke test on the NPU
bash scripts/start-p4-full.sh [--tokens 16]
```

Many `pN_*_npu.py` scripts accept `--compile-only` for checking without hardware. There is no linter/formatter configured.

## Environment constraints

- NPU access requires `/dev/accel/accel0`. The agent sandbox typically **cannot** run on the NPU: edit, compile and run host tests here, then batch the work and ask the user to run the `start-*.sh` script in their own terminal. Don't repeat long benchmarks needlessly.
- Scripts and tests set `NPU_RUNTIME=hrx`, `NPU_CACHE_HOME=artifacts/npu-cache`, `OPENBLAS_NUM_THREADS=2`, and prepend `ROOT` and `ROOT/src` to `sys.path` (so imports are `from iq2... import` and `from scripts.pX import`).
- Models and the GGUF are fetched via pinned HTTP Range requests where possible; the full checkpoint lives at `artifacts/p4/complete-model/`.

## Architecture

- `src/iq2/` — Python package with IRON operators and host references. Pattern: `*_operator.py` builds the IRON graph, paired `*.cc` files are AIE core kernels (e.g. `kernel*.cc`, `fused_tile.cc`, `gemv_tile.cc`, `gguf_decode.cc`), `*reference.py` / `oracle.py` / `q5_oracle.py` are host references checked against the original GGML functions (built from pinned sources in `artifacts/upstream-sources/`).
  - `compact_gguf.py` — GGUF index, layouts, read-only mmap and tensor views (`MappedGGUF`).
  - `gguf_operator.py` + `gguf_decode.cc` — mixed-format NPU decoder (8 cores, 4096-block batches of 180-byte records).
  - `full_engine.py` — copies the SDK's Gemma engine sources (verifying an audited SHA256), then rewrites them with anchored text replacements (`replace_body`, allocation anchors). These raise if the SDK source changes; anchors must match exactly once.
- `src/compat/` — C++ headers/CMake fragments injected into the FastFlowLM extension build (`*_overrides.hpp`, `*_source.cmake`). `p4_compact_weights.hpp` (shared mmap views), `p4_embedding.hpp` (per-row Q5_K embedding lookup with scales), `p4_full_overrides.hpp` (projections, workspace, GEMM, norms, head). `p0_sdk_includes.hpp` is force-included via `FLM_OVERRIDE_FLAGS` to fix a missing `<climits>` in SDK 0.1.0 with GCC 16.
- The installed SDK sources in `.venv` are never modified; builds work on copies under `artifacts/`.

## Key technical facts (non-obvious)

- The "IQ2" GGUF mixes formats: 241 IQ2_XXS, 39 Q2_K, 35 Q4_K, 2 Q5_K (embedding tables, ~1.89 GB, also used as LM head), 1 BF16, 283 F32.
- Mapping a compressed file isn't enough: the original engine pre-allocates ~1.23 GB of projection buffers and ~3.1 GB of Q8 embedding tables; these must be replaced, not supplemented.
- GGUF embeddings lack scales the Q8 checkpoint had baked in: multiply by `sqrt(1536)` for token embeddings and `16` for per-layer embeddings at lookup; the head uses token-table weights without that scale.
- Prefill and decode are separate code paths in the engine; swapping a prefill projection doesn't affect decode. The current P4 route reuses prefill for decode (slow, 512-row GEMM padding).
- BF16 and BFP16 are different memory contracts; block ordering for DMA/GEMM is part of the contract.

## Evidence discipline

- Acceptance requires exact comparison (bitwise BF16, treating ±0 as equal) against references using the **same GGUF weights** — do not loosen tolerances to accept divergence, and don't require equality with a differently-quantized Q4NX checkpoint.
- Compilation alone is `compile_pass`, not hardware approval. Don't claim model support, RAM savings or speedups without measured evidence; state limits explicitly in docs/results.
- On failure, record intermediate values (inputs/weights/outputs go in `run-*/diagnostic/`).
- P8 hybrid prefill (`docs/P8-results.md`): prompt in chunks of 16 tokens; q/o/up_gate/down on the NPU via `PrefillProj` (`src/flm_iq2/prefill_proj.*`, `iq2p_m.h`; bit-identical per token to the decode kernel, check with `scripts/p8_prefill_check.py`), reading the layer BOs; everything else on the CPU in fp32 (`src/compat/p8_overrides.hpp`). Build `scripts/build-p8-engine.py` → `artifacts/p8/engine` (reads P7.1 artifacts; don't edit P7-hashed files such as `scripts/p7_run.py`, `src/flm_iq2/engine.py`, `src/compat/p7_source.cmake`, or P7.1 and P8 builds go stale). Run `bash scripts/start-p8.sh`; `FLM_P8_PREFILL=0` = P7.1 prompt path, `FLM_P8_DEBUG=1` = per-layer stats. In the blob only `pli_down` is BF16; `pli_gate`/`pli_up` are IQ2P (P8 reads them from the GGUF). Typed `buffer<T>::size()` counts elements.
- P8.5 speculative decode (`p8::forward`): prompt-lookup drafts verified through the hybrid chunk path; kept per-position hidden states answer the following `forward()` calls (head only). `FLM_P8_SPEC=0` / `p8_run.py --no-spec` disables it; gate knobs `FLM_P8_SPEC_NGRAM|MIN_DRAFT|MAX_DRAFT|COOLDOWN`. `PrefillProj(groups=1)` (`p8_*_half.bin`) computes only the first 8 tokens at half cost. The P0 collector puts `Trial NNNN` in each request's system prompt: outputs differ between requests by design; compare runs only at the same trial index.
