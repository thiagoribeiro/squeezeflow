# FastFlowLM Turbo — IQ2/IQ3 on the XDNA2 NPU (history of phases P0–P7)

This was the project's README during phases P0–P7. It is kept as a history of
the work; the current overview is the repository's [README](../README.md).

An experiment to keep GGUF weights compressed in RAM and dequantize blocks on
the NPU, reusing the FastFlowLM engine. The first target is IQ2_XXS.

P0 passed: environment, operators and the Gemma E2B integration ran on the
Krackan NPU. In the ten original/IRON pairs, text, tokens and logprobs were
equal. On this load, prefill went from 114.44 to 127.27 tok/s and TTFT from 731
to 658 ms; decode stayed near 27.4 tok/s and PSS at 6.22 GiB. These P0 results
are Q4NX/BFP16, without IQ2. The IQ2_XXS host decoder and repacker passed
against GGML's original function on 20.7 million synthetic weights and one tile
from a real GGUF. The 12 IRON operator cases passed on NPU2 through HRX, in both
layouts, with equal BF16 bits. The scalar version reached 9.88 million
weights/s in P1's largest case. P2 also passed: vector decoder and local tile
consumption on the NPU, with the limits recorded in the report. P3's first
isolated projection also passed on the NPU, including decoder, local packing and
multiplication fused on 1/4/8 cores, without an expanded weight matrix in DDR.
P3.4 then passed: an IQ2 prefill Q projection in the real engine, eleven calls
bit-identical to the control and ten 32-token generations completed. P4 then ran
the whole GGUF text model on the NPU in a short test. Quality and practical
speed were still pending, below.

- [Work plan](PLAN.md)
- [Consolidated state and findings on 2026-12-05](STATE-2026-12-05.md)
- [Detailed next steps](NEXT-STEPS.md)
- [P4.1 results (GGUF GEMV, 3.6 tok/s)](P4.1-results.md)
- [P4.2: llama.cpp reference on the same GGUF](P4.2-results.md)
- [P4.3: paired RAM and speed (PSS −71%)](P4.3-results.md)
- [P4.4: server without Q4NX weights](P4.4-results.md)
- [P6: decode optimization (up to 15.5 tok/s)](P6-results.md)
- [P7: decode through the NPU's fused layer (32.5 tok/s, above llama.cpp CPU)](P7-results.md)
- [Initial audit and blockers](P0.md)
- [P0 result and decision](P0-results.md)
- [First IQ2_XXS step](P1.md)
- [P1 result and decision](P1-results.md)
- [P2 optimization work](P2.md)
- [P2 result and decision](P2-results.md)
- [IQ2 projection in P3](P3.md)
- [Partial P3 result](P3-results.md)
- [Single-token projection and decode integration](P3-decode.md)
- [IQ2 Q in the fused decode layer](P3-layer.md)
- [Wiring the decode array into the engine](P35-engine.md)
- [Selected versions](../toolchain-lock.json)

## Priority at the time: compressed model in RAM and inference on the NPU

```bash
bash scripts/start-p4-full.sh
```

The reaffirmed goal is to run IQ2/IQ3 models inside FastFlowLM, keeping the
weights compressed and demonstrating RAM savings during inference. Performance
is optimized later; 20 tokens/s is a future goal, without blocking the first
functional integration.

The extension for the whole GGUF text model passed: eleven matrix tests, eight
traversals of the 35 layers and eight generated tokens. The command above
repeats that smoke test. It used 1.48 GiB of PSS, with no swap, and reported
only 0.10 tok/s. The output is still too short to validate quality. This first
route uses a per-matrix workspace and reuses prefill for decode. Next work:
GEMV for single-token generation and a complete answer. Contract and limits in
[P4-full.md](P4-full.md).

Inspecting the Gemma IQ2 found 601 tensors: 241 IQ2_XXS, 39 Q2_K, 35 Q4_K, two
Q5_K, one BF16 and 283 F32. The file has 2.43 GB, 1.89 GB of it in the two Q5_K
embedding tables. The loader keeps this mix compressed and exposes embedding
rows without expanding the whole table. Recognizing the storage does not yet
implement NPU consumers for all these formats. Details in [P4.md](P4.md).

The full checkpoint was downloaded and its SHA256 checked against the author's.
The extension `artifacts/p4/engine-embeddings/bundle/` compiled: it replaces the
two resident Q8 tables with Q5_K rows read straight from the GGUF. Embedding
lookup stays on the CPU, as in the earlier engine; the projections and head
stay on the Q4NX/NPU path at this intermediate step.

The earlier test (`bash scripts/start-p4-embeddings.sh`) ran ten generations
with the earlier engine and ten with the embeddings extension, checking the
prefill/decode captures against GGML and RSS/PSS/swap. Unpacking 24 real rows
had already passed on the host, with equality in FP32 and BF16. Run
`run-20261205T145058.741164Z` passed: ten 32-token generations, NPU completions
confirmed and four embedding captures exact against GGML. Sampled peak PSS
dropped from 6.21 to 3.27 GiB (47.37%), with no swap in the processes. Median
decode went from 28.30 to 28.81 tok/s; that small difference does not establish
a speed gain. The complete baseline was reused with verified hashes. Decision:
`artifacts/p4/engine-embeddings/decision.json`.

That embeddings extension did not yet replace the Q4NX projections with the
GGUF's IQ2/Q2_K/Q4_K weights. Texts can change because the embeddings come from
another quantization; the whole model's quality comparison was still pending.

To repeat only the inventory over HTTP ranges, use
`.venv/bin/python scripts/p4_index_model.py`; with a local file, add
`--gguf /path/model.gguf`. To prepare the full checkpoint again, use
`bash scripts/start-p4-model.sh`.

The audit found 1,229,783,040 bytes in the old projection buffers. The new full
extension replaces those allocations and connects the GGUF decoder to the NPU
GEMM; the first native test passed. The process RAM reduction was already
demonstrated in the embeddings scope; the first inference of the whole GGUF
also passed, with quality and practical speed still pending. Plan in
[PLAN.md](PLAN.md).

The earlier numerical diagnosis was preserved: the fixed engine generates the
same 320 tokens, but fails strict equality of the probabilities. On the last
captured layer, our output is exact against the CPU and the original stays
within the official limit. Details in [P35-engine.md](P35-engine.md).

## RAM and performance evidence

| Scope | Measured evidence | Reach |
| --- | --- | --- |
| P0 engine with Q4NX weights | Prefill 114.44 → 127.27 tok/s; TTFT 731.32 → 658.35 ms | Gain with IRON operators, without IQ2 |
| Isolated IQ2 projections | Local unpacking and multiplication, without an expanded W matrix in DDR | Memory-reducing mechanism validated; does not measure a model's total RAM |
| Single-token IQ2 Q projection | Best variant 1.088 ms; expanded BF16 control 0.192 ms | IQ2 still about 5.7 times slower in this test; the control uses more weight bytes |
| Q5_K embeddings in the engine with Q4NX/NPU projections | PSS 6.21 → 3.27 GiB (47.37% less), no swap; decode 28.30 → 28.81 tok/s | Ten generations per arm; partial integration, whole-model quality pending |
| Whole IQ2 GGUF, text | Eight-token smoke test; PSS 1.48 GiB, no swap; reported decode 0.10 tok/s | Complete execution proven; useful answer and practical speed pending, no paired RAM comparison |

The current adapter still uses large frames and buffers for compatibility. P4
removed the resident copies of the embeddings; the projection buffers still had
to be replaced. Sources: [P0-results.md](P0-results.md),
[P3-decode.md](P3-decode.md) and [P4.md](P4.md).

## Fused layer with IQ2 Q approved

```bash
bash scripts/start-p3-layer.sh
```

The test runs a whole SWA layer: Q uses the real Gemma IQ2 and the other weights
are synthetic Q4NX/BF16. It checks normalization, attention, MLP and the K/V
cache, including the window limits. The 20 checks passed on the NPU, including
Q4NX passthrough, real/zero Q and restoration at contexts 37/511/512/700.
Consolidation: `artifacts/p3/layer/layer-decision.json`. It keeps the old
transfer frames as a correctness bridge, with no RAM-savings conclusion. It
stays separate from the server. Contract and acceptance in
[P3-layer.md](P3-layer.md).

## Single-token projection: correctness approved, 15.4% less time

```bash
bash scripts/start-p3-decode-fast.sh
```

The M=1 IQ2 projection passed on the NPU: eight synthetic probes and nine with
the Gemma weights, all bit-identical to the SDK control. For Gemma, the median
was 1.292 ms against 0.192 ms for the control with already-expanded BF16
weights. Correctness approved, still without a time advantage. Consolidation:
`artifacts/p3/decode/gemv-decision.json`.

The profile also passed: full Gemma 1.287 ms, unpacking without MAC 1.179 ms,
MAC without unpacking 0.209 ms and transfers 0.109 ms. This points to the
decoder as the first target; these times are not additive components. Evidence:
`artifacts/p3/decode/profile-decision.json`.

Both variants passed on the NPU with bit-identical results. In the same Gemma
session, baseline 1.286 ms, `unrolled66` 1.088 ms and `aligned68` 1.075 ms.
`unrolled66` was selected: 15.4% less time, same compact bytes and local
memory. Alignment adds 3.03% to the cache for a further 1.23% time reduction in
that session. Evidence: `artifacts/p3/decode/fast-decision.json`. The 100 host
tests passed.

The command above repeats the comparison. It stays isolated: the model's decode
remains Q4NX. The selected projection is still slower than the expanded BF16
control; no global RAM or tokens/s gain is demonstrated. The next milestone is
integrating IQ2 Q into the fused layer, keeping K/V and norm/RoPE. Contract and
limits in [P3-decode.md](P3-decode.md).

## Approved: one IQ2 projection inside FastFlowLM

```bash
bash scripts/start-p3-prefill.sh
```

The command extracts only the Q tensor of Gemma E2B's layer 0 in IQ2_XXS,
prepares its package and runs the extension in the FastFlowLM server. The GGUF
is pinned by commit and read through HTTP ranges: it does not download the whole
GGUF. The source is
[Gemma-4-E2B-it-GGUF](https://huggingface.co/san27079/Gemma-4-E2B-it-GGUF/tree/b4cb0ba1e9f3a66a853879b7c94e4b41b74ed99a).

The extension and the M256/K1536/N2048 operators compiled; the 87 host tests
passed. After fixing the control's packing, run
`artifacts/p3/prefill/run-20261204T155755.459139Z/result.json` passed with
`single_prefill_projection_integration_pass` and confirmed NPU dispatch. Warmup
and ten requests compared 524,288 elements per call, with no bit differences
against the official GEMM with the same IQ2 weights. The native output was
consumed by the rest of the model, which generated 32 tokens per request. The
capture also passed the SDK's original numerical bound. Consolidation:
`artifacts/p3/prefill/prefill-decision.json`.

It is a hybrid correctness test: only this prefill projection uses IQ2. The rest
and decode stay Q4NX; the old buffers still exist. The comparison mode does
extra computation and does not measure a whole model's RAM/speed gain. It uses
the Gemma already acquired in P0 and its own temporary server. Evidence:
`artifacts/p3/prefill/run-*/result.json`. The next milestone was P3.5:
validating the M=1 IQ2 projection and its connection to the token-generating
path, whose execution uses a different runlist from prefill.

## Input cache: correct, no speed gain

```bash
bash scripts/start-p3-cached.sh
```

Compares the approved 1.650 ms version with one that keeps A in the NPU's
intermediate memory and reuses that copy. On the real tensor, the scheduled
read of A from RAM drops from 8 MiB to 512 KiB per call. The new path adds a
512 KiB cache on the NPU and keeps the 60,704 local bytes per core. The cache is
reloaded on every call; the IQ2 weights still have no expanded external copy.

The 80 host tests and the NPU run passed, including swapping input and weights.
In the same session, however, the real tensor took 1.663 ms with the cache
against 1.639 ms without it; on the synthetic one, 0.224 against 0.207 ms. There
was no latency advantage at the tested shapes, and the cache adds intermediate
memory. The batched version below stays selected. Reports:
`artifacts/p3/cached-npu-*/result.json` and `artifacts/p3/cached-decision.json`.
Integration of a prefill projection was approved in P3.4 above.

## Repeating the batched-transfer experiment

```bash
bash scripts/start-p3-batched.sh
```

Compares the approved 1.994 ms version with a sequence that sends all rounds in
a single stream. In the real case, synchronized groups drop from 16 to 1 and
transfer tasks from 272 to 17. The amount of data and the 60,704 local bytes per
core stay the same. The compiled compute image is identical byte for byte; only
the DMA commands change.

The 75 host tests and the native test passed: four full projections equal to the
SDK, four diagnostic controls, one-hot, zeros, weight swapping and repetition.
In the same session, the real tensor dropped from 2.050 to 1.650 ms, a 19.54%
time reduction, without increasing local memory. That is 30 calls per
configuration; still an isolated projection. The SDK control with prepared BFP
took 0.209 ms and does not include the IQ2 preparation.

Reports: `artifacts/p3/batched-npu-*/result.json` and
`artifacts/p3/batched-decision.json`. The later cache test above kept
correctness but did not improve latency. The choice stays this batched stream.
Engine integration was still pending.

## Repeating the weight-reuse experiment

```bash
bash scripts/start-p3-tiled.sh
```

Compares blocks of 64, 128 and 256 rows on eight cores. On the real tensor, the
largest block unpacks each weight once instead of four times, and cuts the
transfer groups from 64 to 16. The cost is more local memory: 23,840, 36,128 or
60,704 bytes per core, depending on the block size.

It also runs controls with transfers only, transfers with the decoder and
multiplication with zeroed local weights. These controls help investigate costs;
their outputs are not valid model computations. The full variants must keep the
official GEMM's bits.

The 70 host tests and the NPU run passed. In the same session, the real time
dropped from 3.906 ms at M64 to 2.663 ms at M128 and 1.994 ms at M256: 1.96×
faster than the M64 path, with the same bits as the SDK control. These are
medians of 30 calls per configuration. The SDK control with BFP already prepared
took 0.213 ms; this optimization does not yet demonstrate a whole-model speedup
nor close the gap to that control.

Six full projections, 18 diagnostic controls and one M512 probe against two SDK
M256 calls passed. Reports: `artifacts/p3/tiled-npu-*/result.json` and
`artifacts/p3/tiled-decision.json`. The next focus was the transfer schedule and
reuse of A; details in [P3-results.md](P3-results.md).

## Repeating the fused IQ2 projection (P3.3)

```bash
bash scripts/start-p3-fused.sh
```

Uses the existing fixture and compares 1, 4 and 8 cores with the official GEMM
on the synthetic and real matrices. The operator receives A, IQ2 and C, with a
fixed local scratch of 23,840 bytes per core, including the data reservation. An
initial permutation of the IQ2 blocks prepares the cache without increasing the
payload; there is no BFP rearrangement on the CPU during dispatch. The 65 host
tests passed.

The native test passed: six BFP tiles and six projection configurations, with
the same bits as the official GEMM, and correct one-hot, zeros and repetition.
On the real tensor, eight cores had a median of 3.873 ms for decode, packing, MAC
and DMA in the same dispatch. The SDK control, with BFP weights already
prepared, took 0.218 ms. That is 30 calls per configuration in one session; one
and four cores showed strong variation in the real case. This proves
correctness and local consumption; performance still needs work. Reports:
`artifacts/p3/fused-npu-*/result.json` and `artifacts/p3/fused-decision.json`.
Memory, traffic and limit details in [P3.md](P3.md).

## Repeating the first IQ2 bridge

The IQ2 → local BF16 → BFP16 bridge and the official GEMM compiled for NPU2. The
contract confirmed bytes and orientation on a rectangular matrix and on the real
1024 × 1024 tensor; 59 tests passed. On the NPU, six format controls, four
IQ2/BFP loads and two M=256 projections were approved. On the real tensor,
conversion and GEMM had separate medians of 2.973 ms and 0.213 ms, with a CPU
copy of 0.632 ms; these are not inference times.

```bash
bash scripts/start-p3.sh
```

The command uses the fixture already acquired in P2. It checks the BFP16
conversion, runs the M=256 projection on both matrices and compares with the SDK
control and its original tolerance. The report goes in
`artifacts/p3/npu-*/result.json`. Compiler logs and errors go in the same
directory.

It is a bridge to validate the contract: the BF16 tiles stay local, but this
projection's BFP16 matrix takes an external buffer and its blocks are
rearranged on the CPU by byte copies. The fused path above removes that
intermediate from the isolated projection. The engine hook and M=1 decode were
still pending. Details in [P3.md](P3.md).

## Comparing the optimized IQ2 variants

P2 has a variant with per-group computation and another with SIMD selection of
32 weights. The host reference passed on 38.01 million weights and the 42
decoder cases passed on the NPU. On the real tensor, the SIMD GGML66 dispatch
dropped from 112.45 to 2.96 ms compared with the scalar one, in one benchmark
session. The ten local-consumer cases also passed: a 32-byte external output and
fixed local buffers up to 4,096 blocks. This does not yet represent model
inference.

In the machine's normal terminal:

```bash
bash scripts/start-p2.sh
```

The command extracts 4,096 blocks from a real GGUF (1,048,576 weights, via
ranges), checks the host reference and compares scalar, per-group and SIMD in
both layouts. There are three rounds of ten measurements, in alternating order,
plus correctness tests and a transfer/zero-generation control. The additional
streaming test links two Workers through a local FIFO and returns a 32-byte
signature, without expanded BF16 output to RAM. That consumer is diagnostic; the
projection was still pending.

The reports are in `artifacts/p2/host-reference.json` and
`artifacts/p2/npu-*/result.json`, with raw times, runtime metadata, source hashes
and buffer allocation. `--synthetic-only` uses synthetic data for throughput and
reuses P1's real tile for correctness, when available.
`--gguf /path/model.gguf` uses a local file.

Correctness is checked separately from latency. The benchmark uses HRX dispatch
as the main measure and records the empty-dispatch subtraction as an additional
estimate. If that calibration comes out null/negative, it keeps the values and
marks it as inconclusive, without computing calibrated throughput. To resume
with the real fixture already acquired and checked on the host:

```bash
.venv/bin/python scripts/p2_npu.py --real-fixture artifacts/p2/real-fixture
```

If the decoders and benchmarks are done and only the consumer is missing:

```bash
.venv/bin/python scripts/p2_npu.py --stream-only --real-fixture artifacts/p2/real-fixture
```

To check without the NPU:

```bash
.venv/bin/python scripts/p2_reference.py --real-fixture artifacts/p1/real-fixture
.venv/bin/python scripts/p2_npu.py --compile-only --real-fixture artifacts/p1/real-fixture
```

## Running the first IQ2 test on the NPU

In the machine's normal terminal:

```bash
bash scripts/start-p1.sh
```

The command extracts one IQ2_XXS tile from a public GGUF pinned by commit, using
HTTP Range, with a 16 MiB transfer limit. It refuses a response that would
download the whole model. It records the source, tensor and the excerpt's hash
in `artifacts/p1/real-fixture/`. The host reference checks the synthetic and
real data; then the IRON operator runs the original 66-byte and the 74-byte SoA
layouts per block, comparing the BF16 bits and measuring ten calls per case with
NPU/HRX timing. It does not load an LLM.

If the server does not accept Range, an existing IQ2_XXS GGUF can be used:

```bash
bash scripts/start-p1.sh --gguf /path/model.gguf
```

To test only the synthetic cases, without network:

```bash
bash scripts/start-p1.sh --synthetic-only
```

The results go in `artifacts/p1/host-reference.json` and
`artifacts/p1/npu-*/result.json`. Success requires exact comparison and NPU
timing; compilation alone gets `compile_pass`, not hardware approval. This is a
scalar correctness decoder, with BF16 output in an external buffer; integration
with FastFlowLM's BFP16 projections and decode was still pending.

Checking without NPU access:

```bash
.venv/bin/python scripts/p1_reference.py
.venv/bin/python scripts/p1_npu.py --compile-only
.venv/bin/python -m unittest discover -s tests -v
```

## Comparing original and IRON Gemma E2B

Both extensions are already compiled with the same GCC. In the machine's normal
terminal, run:

```bash
.venv/bin/python scripts/p0_gemma_compare.py
```

The script checks available memory (the catalog estimate + a 1 GiB margin),
downloads Gemma E2B once and runs the original and IRON arms sequentially. There
are ten measurements at 2k context per arm, plus warmup; the original arm
repeats the first request to measure its variation.

It checks identical weights and payloads, the library mapped by the process,
dequantization/GEMM returns with completed state and the tokens' logprobs. The
result goes in `artifacts/p0/gemma-compare-*/comparison.json`. Numerical
differences beyond the original repeat get `review_required`, without declaring
automatic approval. Logprobs are normalized and do not replace a comparison of
all raw logits.

To check only preparation, libraries and RAM budget:

```bash
.venv/bin/python scripts/p0_gemma_compare.py --prepare-only
```

## Reproducing the start of P0

In a terminal on the machine with network and access to `/dev/accel/accel0`:

```bash
bash scripts/start-p0.sh
```

The script collects the inventory, installs `fastflow-sdk==0.1.0` into `.venv`,
records the resolved dependencies and runs the official NPU self-test. It does
not install drivers, change system packages, kill processes or download models.
The test may fail; that keeps the P0 gate pending.

To collect only the inventory, without installing or running kernels:

```bash
python3 scripts/p0_audit.py
```

## Continuing after the self-test

The operator test has already passed. To measure the baseline and then finish
the extension build, run in the machine's normal terminal:

```bash
bash scripts/continue-p0.sh
```

That command downloads/verifies `qwen3:0.6b` in `artifacts/models`, starts a
temporary loopback server, runs one warmup and ten requests with seed
42/temperature zero/context 2048 and shuts down its own server. It records TTFT,
prefill, decode, RSS/PSS sampled every second and swap activity. It rejects a KV
capacity other than 2048 and reuse of prompt tokens. It selects the NPU backend
from the installed catalog (`flm` for Qwen3), checking the Q4NX format before
loading. Then it runs the extension build, which may download CMake/Cargo
dependencies. It does not close existing applications.

To run only the baseline:

```bash
.venv/bin/python scripts/p0_baseline.py
```

To resume only the build, keeping the already-collected baseline:

```bash
bash scripts/continue-p0.sh --skip-baseline
```

The isolated Q4NX → BFP16 → GEMM test can be repeated without downloading
models:

```bash
.venv/bin/python scripts/p0_operators.py
```

It checks the dequantization bytes against `ProjectionGEMM.pack_b`, compares the
projection with the reference using the upstream operator's tolerance and
measures ten calls per operator with IRON's timing mechanism. The shapes are
M=256, K=1536, N=2048, taken from the official example. The intermediate is in
an external buffer; this test does not demonstrate fusion in local memory nor
IQ2 support. The runtime is explicitly HRX.

The host packing check and compilation can be repeated without the NPU:

```bash
.venv/bin/python scripts/p0_operators.py --compile-only
```

To compile and package the full official extension, without running the model:

```bash
.venv/bin/python scripts/build-p0-override.py
```

That build may download CMake dependencies and Rust crates, using two jobs. The
artifacts and the Cargo cache stay inside the project. `--operators-only`
compiles and stages only the 46 operators/sequences. `--trace-hooks` generates
the diagnostic override, keeping the original calls and recording the first
return of dequantization and Q GEMM. The generated diff goes in
`artifacts/p0/gemma4-gemm-dequant/trace-includes/`. `--stock` uses the original
operators and writes a separate library in `stock-bundle/`, sharing the build
dependencies. The local header `src/compat/p0_sdk_includes.hpp` is included
before each C++ file of the extension, via `FLM_OVERRIDE_FLAGS`, to fix the use
of `UCHAR_MAX` without `<climits>` in SDK 0.1.0 with GCC 16.

The results go in `artifacts/p0/<UTC date>/`. The collector records processes by
name and RSS, without command lines. In the agent's restricted environment, the
process list does not represent the whole desktop.

## Organization

`artifacts/upstream-sources/` contains complete excerpts of files obtained
through the GitHub connector, pinned by commit and checked by Git blob hash.
They are sources for auditing, not full checkouts or installed dependencies. The
original license headers were preserved. Provenance is in the
`provenance.json` and `operator-provenance.json` files in that directory.

Full checkouts, when needed, go in `upstream/`, and models and experimental
caches in `artifacts/`. The existing installation at `/usr/bin/flm` and the
models in `~/.config/flm` were not modified.
