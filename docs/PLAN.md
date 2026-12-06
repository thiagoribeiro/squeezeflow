# Work plan — v0.3

Original date: 2026-12-03; priority updated on 2026-12-04.
Basis: the owner's planning document, version 0.1.

## Goal

Show whether IQ2/IQ3 kept compressed in memory make it possible to run useful
coding models on the Ryzen AI 5 330 with 16 GiB of RAM. Reuse FastFlowLM and
preserve Q4NX, attention, KV cache and the API.

Priority reaffirmed on 2026-12-04: first run the quantized models inside
FastFlowLM using the NPU and demonstrate RAM savings during inference.
Performance comes later. 20 tokens/s is a future optimization goal, not a gate
for integrating the loader/model. IRON is an implementation tool, not the goal
of this effort.

The next deliverable is the compact loader: a full inventory of GGUF tensors,
mapping the weights without full expansion, a manifest for the C++ runtime and
replacement of the persistent Q4NX allocations. Merely preparing a compact
file, mapping weights or running a projection does not approve a whole model
nor RAM savings during inference.

Active deliverable on 2026-12-05: the [whole GGUF text model](P4-full.md) in the
engine, with all projections and head. The extension passed the native test in
`bash scripts/start-p4-full.sh`: eight tokens, eleven matrix tests and eight
traversals of the 35 layers. PSS was 1.48 GiB, with no swap. The first route uses
temporary buffers bounded per matrix, unpacking/GEMM on the NPU and the existing
prefill for decode. This functional acceptance does not approve quality or
practical use: reported decode was 0.10 tok/s. The next work is a single-token
GEMV and validating a complete short answer; the comparative measurement of the
whole GGUF comes later; steps in [NEXT-STEPS.md](NEXT-STEPS.md). The earlier
embeddings proof stays recorded separately.

## First cycle: P0 and P1

| Item | Work | Acceptance | Status |
| --- | --- | --- | --- |
| P0.1 | Inventory hardware, memory, driver, firmware and runtime | Local evidence and visibility limitations recorded | Done; collected on the host on 2026-12-03 |
| P0.2 | Pin a coherent, isolated SDK stack | SDK installed, dependencies recorded and self-test passing on Krackan | Done; doctor and HRX self-test pass |
| P0.3 | Measure a small Q4NX baseline | Fixed model/backend, 2k context, fixed prompt/seed, warmup, 10+ repetitions, TTFT/prefill/decode and memory | Done: Qwen3 0.6B, ten measurements, 100.47 tok/s decode, TTFT 410 ms, sampled PSS 1.84 GiB, no active swap |
| P0.4 | Reproduce the official override | Compilation and execution confirmed on the NPU, logs and output checked | Done: ten Gemma E2B pairs, equal outputs/logprobs, NPU hooks completed |
| P0.5 | Map interfaces and memory | Loader, buffers, compile/dispatch, layout and separate prefill/decode paths | Done, with gaps recorded in P0-results.md: binary converter and fused decode |
| P1.1 | Pin the GGML reference and IQ2_XXS fixtures | Codebooks, signs, scales, limits and real blocks checked | Done; real Qwen3 0.6B sample acquired with hash and provenance |
| P1.2 | Host reference and reversible repacker | Comparison with GGML and exact recovery of the original blocks | Done; 20,709,376 synthetic + 1,024 real weights, bit-for-bit comparison and round trip |
| P1.3 | Isolated IQ2_XXS operator on the NPU | Single shape, bounded memory, output against the reference in the target dtype and proven execution | Done; 12 cases passed through HRX in both layouts, fixed local buffers per tile |
| P1.4 | Feasibility assessment | Correctness, costs, gaps and a GO/conditional/NO-GO recommendation backed by evidence | Conditional GO for P2; correctness approved, scalar throughput ~9.88 Mweights/s needs optimization; see P1-results.md |

P0 gate: do not start a kernel before proving a working stack and reproducing
the override. Compilation without hardware does not satisfy this gate. Gate
approved for the isolated PoC: the full Gemma comparison passed on the host.

P1 gate: do not claim whole-model support or savings during inference just
because the isolated dequantizer is correct. Isolated correctness gate
approved. P2 also passed on the NPU: correct vector decoder, isolated benchmark
and local consumption with fixed buffers. The next deliverable is a
[projection in P3](P3.md), following the assessment in
[P2-results.md](P2-results.md).

## Implementation decisions

- SDK 0.1.0 and its pins are the initial reference. Use wheels in `.venv`;
  build the whole toolchain from source only if needed.
- Distinguish the installed FastFlowLM (1.0.13) from the one included in the
  chosen SDK (1.0.14). New baselines must record this difference.
- Use the SDK's HRX for the experiment. The global XRT's ABI error is real, but
  fixing it is not automatically a precondition for HRX.
- Start with IQ2_XXS. Treat BF16 and BFP16 as different contracts.
- Reproduce the Gemma 4 E2B override, but choose the minimal baseline model
  and the IQ2 integration model separately.
- The audited override covers prefill. Identify the GEMV/decode path and its
  hooks before promising M=1 support.
- Expanded output to an external buffer can serve as an isolated correctness
  proof. Measure that cost and demonstrate local tile consumption before
  claiming the memory/performance goal.

## Following cycles

| Phase | Work | Entry condition |
| --- | --- | --- |
| P2 | Compare GGUF/SoA layout, vectorization, lookup, DMA and buffers | Done for the isolated decoder/consumer: 42 correctness cases, 16 benchmark configurations and ten streaming cases passed; GO for a projection, see P2-results.md |
| P3 | Integrate one prefill and one decode projection | Projections and the isolated IQ2 layer passed on the NPU; RMS correctness validated. The last capture matches the CPU; the original is within the official limit. The engine's strict probability comparison stays failed and preserved as a diagnosis. Whole-model IQ2 bridge pending. |
| P4 | Per-tensor loader/manifest and a small whole model | Smoke test of the whole GGUF text model approved on the NPU: eight tokens, eleven matrix tests and eight traversals of the 35 layers. PSS 1.48 GiB, no swap, reported decode ~0.10 tok/s. Complete-answer quality, GEMV decode and paired RAM comparison pending. See the consolidated state of 2026-12-05 and [next steps](NEXT-STEPS.md). |
| P5 | IQ2_XS/S and IQ3_S according to the real inventory; MoE later | Stable whole model and evidence of useful quality |
| P6 | Optimization, CLI, cache and upstream preparation | After functional integration and memory proof; the goals of 70% of Q4NX decode and 20 tokens/s come later. |

## Metrics and decision

Goals from the planning document, not yet results: a reduction of at least 35%
in the bytes of eligible tensors compared with the real Q4NX. The goals of at
least 70% of Q4NX decode and 20 tokens/s are left for later optimization,
without blocking the first functional integration. Report prefill separately.
Measure padding, external buffers, load peak, RSS/PSS, device/DMA and swap
activity.

Separate IQ2 quantization error, BF16/BFP16 conversion error and projection
error. Use a reference rounded to the target dtype and calibrated tolerances.

In an independent track, initially evaluate five real coding tasks on the
candidates that fit in RAM. Expand to twenty fixed tasks before integrating
into downstream tooling or deciding on a RAM purchase.

GO requires proven NPU execution, correctness and a measurable path to memory
savings. Conditional GO requires a located bottleneck and a testable
hypothesis. A sandbox access failure is not a hardware NO-GO.

## P4 in progress: compact storage before optimization

`compact_gguf.py` indexes the whole file without dequantizing tensors.
`MappedGGUF` exposes read-only views; `p4_compact_weights.hpp` consumes the same
manifest and keeps the mapping alive while any C++ tensor view exists. Bounds,
alignment, IQ2 sizes and the directory fingerprint are checked. Unknown formats
stay opaque; being indexed does not mean having an NPU decoder implemented.

`scripts/p4_index_model.py` inventoried the 601 tensors of the pinned Gemma E2B
IQ2: 241 IQ2_XXS, 39 Q2_K, 35 Q4_K, two Q5_K, one BF16 and 283 F32. The hash of
that inspection covers metadata and the directory, not all the weights. The
compressed file has 2,430,176,480 bytes. The Q5_K embedding tables add up to
1,891,631,104 bytes; they need consumers that avoid full expansion. The file's
IQ2 name does not imply a single format.

`bash scripts/start-p4-model.sh` prepares the full file, with download resume
and SHA256 checked against the LFS pointer of the published commit. The C++ test
maps the weights and accesses compressed embedding rows. The full file and the
C++ test passed. The published hash was verified. A separate extension now
replaces the two resident Q8 tables with Q5_K views of the GGUF, unpacking the
rows on the CPU. The projections stay Q4NX on the NPU.
`bash scripts/start-p4-embeddings.sh` runs the comparison in the engine and
measures RAM. After the marker fix, the candidate's ten generations passed, with
four exact captures against GGML. Sampled peak PSS dropped from 6.21 to
3.27 GiB, with no swap in the processes. Median decode was 28.81 tok/s. This
result approves only the embeddings integration, keeping the Q4NX
projections/head on the NPU.

The audit `artifacts/p4/allocation-audit.json` finds 1,229,783,040 bytes in the
current projection BOs. The constructor allocates and zeroes them before
loading. To save RAM, the integration must replace that path and the matching
load, and ensure prefill/decode consume the compact weights without keeping a
full Q4NX copy. Attention/KV, embedding, head, scratch and load peak are part of
the final measurement.

Next deliverables: a compressed cache/layout for the projections with bounded
temporaries; integration of allocations/load and NPU consumers for the needed
formats; running a small whole model; RAM and quality comparison. Contracts in
[P4.md](P4.md). IQ3 comes after the first whole IQ2 run. The speed goal stays in
later optimization. The basic loader alone does not close P4.
