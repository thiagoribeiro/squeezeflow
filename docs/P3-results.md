# Partial P3 result — first IQ2 projection

Decision: **P3.4 approved for an IQ2 prefill Q projection in the real engine**.
The initial bridge and the projection with fused decoder/packing/MAC ran on the
Krackan NPU through HRX. The new path removes the external expanded weight and
keeps the official GEMM's bits in the tested configurations. Full P3 still
depends on validating M=1 decode and widening the scope; the fused projection's
performance still needs optimization.

The isolated M=1 also passed on the NPU, with 17 probes bit-identical to the
SDK. For Gemma, IQ2 took 1.292 ms against 0.192 ms for the expanded BF16
control. The profile also passed, pointing to unpacking as the first target.
The variants also passed on the NPU; unrolled66 was chosen for the next
integration, 15.43% less time on Gemma with the same bytes. To repeat:
`bash scripts/start-p3-decode-fast.sh`; 100 host tests passed, details in
[P3-decode.md](P3-decode.md).

The integrated run `artifacts/p3/prefill/run-20261204T155755.459139Z/result.json`
passed: eleven M256/K1536/N2048 projections bit-identical to the control, ten
requests with 32 generated tokens and the SDK's original bound approved on the
real capture. Consolidation with checked hashes:
`artifacts/p3/prefill/prefill-decision.json`. Only layer 0's Q in prefill uses
IQ2; no conclusion about the model's RAM or speed gain.

## Evidence

`artifacts/p3/npu-20261204T103753.566042Z/result.json` has
`projection_bridge_pass`, `hardware_dispatch: true`, SDK 0.1.0 and the HRX
runtime.

- Six native BFP16 controls passed byte for byte, including signed zeros, known
  mantissas, random values and extreme scales.
- Four IQ2/BFP converter loads passed byte for byte against the SDK: extreme
  scales, full coverage of indices/signs/sub-scales, a synthetic rectangular
  matrix and the real GGUF tensor.
- The projections `M=256,K=512,N=128` and `M=256,K=1024,N=1024` passed. The
  rearranged bytes match `ProjectionGEMM.pack_b(W.T)` and the output is
  bit-identical to the control GEMM with those bytes.
- The comparison with `A @ W.T`, using the same BF16 weights, passed the SDK's
  official bound unchanged: 32,768 elements in the synthetic case and 262,144
  in the real one, with no violations. This result does not mean zero error
  against the BF16 matmul: the path includes the BFP16 conversion.
- The one-hot test recovered exactly the BFP values of the expected column of
  W, with zeros of different signs treated as equal values.
- The outputs stayed correct after the timed calls. The hashes of the sources
  and the fixture were checked. The consolidated manifest is in
  `artifacts/p3/bridge-decision.json`.

## Costs on the real tensor

Weights of `blk.0.attn_k.weight`, 1024 × 1024. Dispatch is the full time from
submission to completion, including host/driver overhead. The steps were
measured separately, so do not add their medians as if they were a pipeline or
inference latency measurement.

| Step | Time | Measure |
| --- | ---: | --- |
| IQ2 → local BF16 → BFP16 | 2.973 ms | Median of ten dispatches |
| Block rearrangement on the CPU | 0.632 ms | One measured call |
| ProjectionGEMM, M=256 | 0.213 ms | Median of ten dispatches |

The CPU copy was a single sample; the benchmark came from one session. The data
points to weight preparation as this bridge's main cost. The fast isolated GEMM
must not be presented as the IQ2 path's time. That cost motivated the fused
experiment below, which produces the layout locally and distributes the
decoder.

On the real tensor, the extra BFP error against the BF16 weights had a maximum
absolute of 0.0036621 and a mean of 0.0002286 in the host reference. The native
projection against the BF16 matmul had a maximum absolute error of 0.1875 and a
mean of 0.011087, within the official bound. Conversion error and projection
error stay separate metrics; they are not LLM quality assessments.

## Memory and limits

The real payload has 270,336 IQ2 bytes. Each BFP copy takes 1,179,648 bytes.
The converter does not write the full BF16 tensor to DDR, but this bridge
materializes the full BFP and uses host/device copies to rearrange its blocks.
The host reference still keeps 2 MiB of BF16 weights to check the outputs. The
control test also has its own buffers.

The sum of the FIFOs and data reservations of the converter's two Workers stayed
fixed at 12,048 bytes across the tested loads. That total excludes stack, code,
pages, external BFP intermediates and runtime buffers. The SHA-256 of the
native BFP in `(N,K)` order for the real tensor is
`6d90a1ef9fe1db2272b9571be11e8a0190fef1c5e024cceae9985a53d41553bc`, checked
against the host encoder from the original fixture.

So P3.1 and P3.2 passed for the isolated M=256 bridge. The fused P3.3 path also
passed on hardware, per the next section. P3.4 prefill integration and P3.5
decode were still pending. No LLM was loaded, no projection was swapped in the
engine, and neither total RAM savings nor tokens/s were demonstrated.

## P3.3 — Fused projection approved on the NPU

The prototype with decoder, BFP packing and MAC on the same core compiled on
1/4/8 cores for the two matrices above. A smaller M64/K256/N64 shape also
compiled. Evidence: `artifacts/p3/fused-npu-20261204T111405.134219Z/result.json`,
with `compile_pass` and `hardware_dispatch: false`.

The ABI has only A, IQ2 weights and C. The program declares 19,744 bytes of
FIFOs/scratch and a 4,096-byte data reservation per core, 23,840 in total,
independent of M/K/N across the compiled shapes. There is no expanded weight in
DDR. That total excludes code, stack, gaps/alignment and runtime. The host
contract for block order and DMA passed on both matrices, and the 65 tests
passed. The later native run is in
`artifacts/p3/fused-npu-20261204T112129.117868Z/result.json`, with
`fused_projection_pass` and `hardware_dispatch: true`. The hashes of the
sources, the fixture and the compiled allocations were checked in the
consolidation `artifacts/p3/fused-decision.json`.

Six local BFP tiles passed byte for byte, as did six M256 configurations (two
matrices × 1/4/8 cores), all with zero bit differences against the control
GEMM. The SDK bound against the BF16 matmul passed unchanged. One-hot, zeros,
equality across core counts and repetition after the timed calls passed. On the
real tensor, the error against the BF16 matmul was a maximum of 0.1875 and a mean
of 0.0112912, including the BFP conversion. The synthetic matrix uses
wide-amplitude scales; its absolute error must not be read as the error observed
on the real weights.

### Measured latency

Dispatch includes submission to completion, IQ2 decoder, local packing, MAC and
DMA of the fused path. The table uses the median of the 30 samples, taken in
three rounds of ten calls in a single session.

| Configuration | Synthetic M256/K512/N128 | Real M256/K1024/N1024 |
| --- | ---: | ---: |
| Fused IQ2, 1 core | 1.603 ms | 46.958 ms |
| Fused IQ2, 4 cores | 0.561 ms | 6.576 ms |
| Fused IQ2, 8 cores | 0.385 ms | 3.873 ms |
| SDK control, BFP already prepared | 0.139 ms | 0.218 ms |

The control does not include IQ2 decoding or weight preparation. In the real
case, the per-round medians varied between 26.003 and 58.741 ms on one core, and
between 6.560 and 12.491 ms on four cores. Eight cores stayed between 3.849 and
3.900 ms in the medians, with outliers of up to 8.403 ms in individual calls.
That spread prevents assigning a clean scaling ratio to the number of cores.
There is no comparable measurement of the earlier bridge's full pipeline; adding
its medians would not demonstrate a speedup of the new path.

The goal of this deliverable was reached for the isolated projection:
compressed weights as input, no expanded W matrix in DDR and fixed local tiles.
The benchmark does not demonstrate the model's total RAM savings, since the test
keeps BF16/BFP controls and its own copies. The initial cache preparation is
still a CPU permutation of the IQ2 blocks; there is no per-dispatch BFP
rearrangement.

The next work is measuring the DMA/synchronization costs and testing more reuse
of A before assessing performance in integration. Traffic of A varies with the
broadcast and the weights are reread for every M64; the costs derived from the
schedule are in [P3.md](P3.md). To repeat: `bash scripts/start-p3-fused.sh`.

## Weight reuse — measured gain on the IQ2 path

The next experiment passed on the NPU with `tiled_experiment_pass` in
`artifacts/p3/tiled-npu-20261204T113856.095846Z/result.json`. The consolidation
`artifacts/p3/tiled-decision.json` records checked hashes of the sources and
fixture, compiled allocations and the 780 dispatch samples. There are six full
projections, 18 diagnostic controls and one M512 probe. All projections matched
the SDK bit for bit, kept its numerical bound and passed one-hot, zeros and
repetition. The M512 probe matched two independent, concatenated calls of the
M256 SDK control.

The M128/M256 variants reuse the W tile for more rows before loading the next.
The M256 variant unpacks each weight once in the real M256 case, against four
times at M64; synchronized groups drop from 64 to 16. Reads of A stay at
8,388,608 bytes by the schedule. There is no expanded weight in DDR nor a BFP
permutation on the CPU.

### Full projections, eight cores

Medians of the 30 calls per configuration, in three rounds in the same session.
The IQ2 time includes decode, local packing, MAC, DMA and dispatch overhead. The
SDK control receives prepared BFP and does not include IQ2.

| Configuration | Synthetic M256/K512/N128 | Real M256/K1024/N1024 | Local bytes/core |
| --- | ---: | ---: | ---: |
| IQ2, M64 block | 0.385 ms | 3.906 ms | 23,840 |
| IQ2, M128 block | 0.273 ms | 2.663 ms | 36,128 |
| IQ2, M256 block | 0.220 ms | 1.994 ms | 60,704 |
| SDK control, prepared BFP | 0.136 ms | 0.213 ms | Outside the IQ2 scratch comparison |

M256 was 1.959× faster than M64 on the real tensor, cutting the time by 48.95%.
On the synthetic one, the gain was 1.749×. The M64 baseline was measured in this
same run; the gain does not depend on comparing different sessions. The
per-round medians in the real M256 case were 1.998 / 1.992 / 1.999 ms, with a
minimum of 1.973 and a maximum of 2.102 ms across the 30 calls. It is a single
session, not yet generalized to other shapes or concurrent use.

The local budget grows with the chosen block, but stays bounded by that tile.
M256 uses 485,632 declared bytes across the eight cores, including the data
reservations. Code, stack, gaps/alignment and runtime are outside that sum. The
local payloads of each diagnostic mode match those of the full mode with the same
tile; the stack measured by the compiler varies with the mode. The test keeps
expanded weights for reference and control, so it does not measure a model's
total RAM savings.

### Cost controls, real tensor

| Diagnostic mode | M64 | M128 | M256 |
| --- | ---: | ---: | ---: |
| Transfers and zero output | 2.118 ms | 1.471 ms | 1.312 ms |
| Transfers + decoder/packing, no MAC | 3.256 ms | 2.003 ms | 1.380 ms |
| Transfers + MAC with zero local W, no decoder | 2.447 ms | 1.976 ms | 1.684 ms |

These modes consume the same FIFOs and produce zeros by definition; they do not
represent valid model computations. Disabling work changes backpressure and
overlap. The times are not additive components and must not be subtracted to
assign an exact cost to the decoder or the MAC.

Even without decoder/MAC, M256 still takes 1.312 ms. That suggests investigating
the transfer/synchronization schedule and more reuse of A before focusing the
next cycle only on the decoder. The comparison with the prepared SDK also shows
room for optimization: the full IQ2 projection still takes about 9.34× that
control's dispatch.

The current choice is M256 for this M256 projection, keeping M64 as the
baseline. Engine integration, M=1, IQ3, total RAM and tokens/s remain pending.
To repeat: `bash scripts/start-p3-tiled.sh`.

## Batched DMA — extra gain without changing the computation

The initial compilation was preserved in
`artifacts/p3/batched-npu-20261204T115000.734375Z/result.json`, with
`compile_pass` and `hardware_dispatch: false`. The host contract for both
fixtures and the 75 tests passed. The variant inherits the same compute graph
and replaces only the transfer sequence.

The audit confirmed the same PDI, byte for byte, in each comparison. In the real
case, the new flow uses one group of 17 tasks against 16 groups of 17, all
awaited/released. The compiled commands dropped from 44,624 to 2,804 bytes. A,
IQ2 and C keep the same amount of data; the footprint stays at 60,704 local
bytes/core, with no external expanded W.

The native run passed in
`artifacts/p3/batched-npu-20261204T115910.410860Z/result.json`, with
`batched_experiment_pass` and `hardware_dispatch: true`. The consolidation
`artifacts/p3/batched-decision.json` checks the sources, fixture, allocations,
PDI and the 300 dispatch samples. Four full projections passed, with the same
bits as the SDK and its original bound, and four transfer controls. One-hot,
zeros, swapping the weights for zero scales and restoring the original weights
also passed, including repetition after the timed calls.

### Latency in the same session

Medians of the 30 calls per configuration, in three rounds, in an order shuffled
with a fixed seed. The full path includes IQ2, local packing, MAC and DMA; the
SDK control receives prepared BFP and does not include the IQ2 cost.

| Configuration | Synthetic M256/K512/N128 | Real M256/K1024/N1024 |
| --- | ---: | ---: |
| Earlier M256, separate groups | 0.223 ms | 2.050 ms |
| M256, one batched stream | 0.206 ms | 1.650 ms |
| SDK control, prepared BFP | 0.140 ms | 0.209 ms |

In the real case, the new flow was 1.243× faster, cutting the time by 19.54%,
without increasing the 60,704 local bytes/core. The per-round medians were
1.652 / 1.654 / 1.645 ms; the 30 samples stayed between 1.637 and 1.749 ms. On
the synthetic one, the reduction was 7.57%. It is a single session; the gain
comes from the comparison with the baseline run in that same session.

The transfers-only control dropped from 1.339 to 0.896 ms in the real case,
keeping the same amounts of data. It returns zeros and does not represent a
valid projection. Differences between modes are not additive components of the
full path's cost.

The new batched flow is the current choice for the two tested projections.
There are still 8 MiB of reads of A for a logical input of 512 KiB on the real
matrix: it is reread 16 times. The hypothesis was tested in the cache experiment
below, with no gain in full latency. The schedule requires a single M tile per
call, here M256. Engine integration, M=1, IQ3, total RAM and tokens/s remain
pending.

To repeat: `bash scripts/start-p3-batched.sh`. Details in [P3.md](P3.md).

## Input cache in a MemTile — correctness approved, no time gain

Compilation approved in
`artifacts/p3/cached-npu-20261204T121334.627363Z/result.json`, with
`compile_pass` and `hardware_dispatch: false`. The host contract and the 80
tests passed. The later native run is in
`artifacts/p3/cached-npu-20261204T121743.368520Z/result.json`, with
`cached_experiment_pass` and `hardware_dispatch: true`.

The variant loads A once per call and reuses it in the MemTile. The DDR payload
of A in the real case drops by construction from 8 MiB to 512 KiB; the internal
flow to the cores still moves 8 MiB. This adds a 512 KiB cache, keeping 60,704
bytes per core, and brings the total declared on the NPU to 1,009,920 bytes,
excluding code, stack, alignment and runtime. The cache is reloaded on every
call, not only in the warmup. There is no external expanded W nor a
transformation of A on the CPU.

The external IQ2/BFP/MAC arithmetic image was checked byte for byte against the
baseline. The configuration image and synchronization change: there is static
DMA in the MemTile and a ring of two A slices per core. Two parts of up to
256 KiB work around each BD's length limit. The locks only publish the cache
after the full load and prevent overwriting while replays are pending. All 17
host tasks are awaited/released.

The compiled buffers do not overlap and stay within the local limits of the
cores and the MemTile. The host test rebuilds the earlier stream from the real
load and replay descriptors, including K/N transitions. The native test approved
four full projections, bit-identical to the SDK and within the original bound,
plus four diagnostic controls. One-hot, zeros, A/weight swaps, restoration and
repetition after the benchmark passed. The consolidation
`artifacts/p3/cached-decision.json` checks hashes of the sources and fixture,
arithmetic objects, allocations and the 300 timed samples.

### Comparison in the same session

Medians of three rounds of ten calls, in shuffled order. The cache is reloaded
on every call, not prepared only in the warmup.

| Configuration | Synthetic M256/K512/N128 | Real M256/K1024/N1024 |
| --- | ---: | ---: |
| Batched without cache, full | 0.207 ms | 1.639 ms |
| MemTile cache, full | 0.224 ms | 1.663 ms |
| SDK control, prepared BFP | 0.142 ms | 0.213 ms |
| No cache, transfers only | 0.164 ms | 0.898 ms |
| Cache, transfers only | 0.168 ms | 0.728 ms |

The full median with the cache was 1.44% higher on the real case and 8.16%
higher on the synthetic one. On the real case, the per-round medians were
1.664 / 1.663 / 1.657 ms with the cache, against 1.644 / 1.636 / 1.636 ms
without it. It is a single session; the result is that no advantage was
demonstrated at the tested shapes. The transfer control's gain on the real case
must not be presented as a projection gain: the modes are not additive
components. The benchmark also does not isolate which part of the new
route/synchronization explains the result.

Decision: keep the batched flow without cache as the selected path. The cache
keeps correctness and reduces the scheduled DDR payload, but takes an extra
512 KiB in the real case without reducing full latency. The test stays available
for investigation, without generalizing this result to other shapes or
concurrency conditions.

The next milestone is P3.4: establish the loading contract for the compact
weight and connect a prefill projection in the FastFlowLM engine. Do not swap
one model's weights for another's nor treat an isolated test as whole-model
support. M=1, IQ3, total RAM and tokens/s remain pending. To repeat the cache:
`bash scripts/start-p3-cached.sh`. Limits and procedures are in [P3.md](P3.md).

## Preparing the prefill hook — compilation approved

A separate bundle was compiled to replace only Gemma E2B's layer 0 Q projection
with IQ2, M256/K1536/N2048. Evidence: `artifacts/p3/prefill/build.json`, status
`extension_built`, `hardware_dispatch: false`. The P0 library kept the same
hash. The initial 85 host tests passed, including the binary/C++ package and
named GGUF extraction. The origin and orientation of the Q weight were audited
in `artifacts/p3/prefill/source-audit.json`.

During preparation, P3.4 was still waiting for the integrated run. To repeat:
`bash scripts/start-p3-prefill.sh`. The test compares each IQ2 output to the
official GEMM using the same dequantized IQ2 weights, captures real activations
for the SDK bound and confirms the loaded library and the NPU completions. It
does not use the Qwen tensor in the Gemma engine.

It is a hybrid correctness model: one IQ2 prefill projection, the other
operations and decode Q4NX. It keeps the old allocations and a BFP control, so it
does not demonstrate global RAM savings, a speed gain or the quality of a whole
IQ2 model. Details and limits in [P3.md](P3.md).

### First integrated run: diagnosing the BFP control

The real Gemma tensor was extracted (811,008 IQ2 bytes). The first call of run
`artifacts/p3/prefill/run-20261204T154137.283304Z` reached the native
projection, but the C++ comparison aborted the request with HTTP 500.

The independent capture of A/Q showed that IQ2 passed the SDK's original bound:
zero violations in 524,288 elements, maximum absolute error 8. The control
failed in 107,362 elements, maximum error 1,204. The cause was packing the BFP
with the isolated test's `ct_k=16` for the engine's official GEMM, which requires
`ct_k=128`. The CPU reconstruction of the wrong read reproduced the control with
a maximum absolute error of 1. Evidence and hashes:
`artifacts/p3/prefill/packing-diagnosis.json`. This validates the diagnosis,
without approving full generation or the fixed bitwise comparison.

The preparer and the compiler now share the official factory; the manifest pins
the geometry/hash and the launcher rejects old controls. The package was
regenerated, keeping the IQ2 tensor and its compact payload. The 87 host tests
passed, including a regression that distinguishes 16/128 packing on asymmetric
weights and rejects old manifests. No tolerance was widened. Repeat
`bash scripts/start-p3-prefill.sh`; it reuses the already-downloaded tensor.

### Integrated repeat approved — P3.4

`artifacts/p3/prefill/run-20261204T155755.459139Z/result.json` has
`single_prefill_projection_integration_pass` and `hardware_dispatch: true`. The
candidate library was confirmed in the server process. The log records eleven
consecutive completions of layer 0's Q, including the warmup, with completed
state and 524,288 bit-identical elements per call. The ten requests ended at the
configured limit of 32 tokens.

The capture of the native and control Q has the same SHA256. The CPU reference
with the SDK's original bound passed again: 524,288 elements, zero violations,
maximum absolute error 8 against the BF16 matmul. The BFP was recomputed with
the official factory and matches the installed file. The hashes of the package,
sources recorded in the build, library, compiled images/instructions, captures
and installed assets were checked in the consolidation
`artifacts/p3/prefill/prefill-decision.json`.

P3.4 is approved in the layer 0/Q/M256/K1536/N2048 scope. It is a single
prefill projection in a hybrid model; the ten short generations of a single
prompt do not assess the quality of an IQ2 model. Compare mode keeps the old
Q4NX/intermediates and computes an extra control. Its times and memory do not
demonstrate a production advantage. The next milestone is P3.5: an isolated M=1
IQ2 projection and an audit of the decode hook/runlist, followed by proven
integration in token generation.

## M=1 preparation — compilation approved, hardware pending

`artifacts/p3/decode/gemv-20261204T161227.917620Z/result.json` has
`compile_pass`, `hardware_dispatch: false`, cases K512/N128 and Gemma Q
K1536/N2048. Native and control use eight cores. The native signature is
A[K]/IQ2/C[N], with no M padding or external expanded weight. The control runs
the SDK's original BF16 `mv` with IQ2 weights dequantized by GGML. The contract
is BF16/RNE and FP32 accumulation, without BFP in this M=1 projection.

Both IQ2 cases declare 12,352 bytes per core including the data reservation,
with an additional measured stack of 1,408 bytes and 17 DMA tasks per call, all
awaited/released. These are compilation numbers, with no evidence of
performance or native numerical correctness. The shared allocation checker now
recognizes BF16 in addition to integers, FP32 and opaque BFP; its test includes
that representation.

The host contract `artifacts/p3/decode/host-reference.json` checks the order of
the weights in the real streams, the repetition of A, single coverage of C, the
independent control and the decode call sites in the pinned SDK. The host
arithmetic model passed the SDK's original budget with random inputs and one
real prefill row (`host-math.json`). These are host proofs; the real row was not
captured in decode. The 93 tests passed.

The next gate is `isolated_M1_GEMV_pass` on the NPU. The later integration
requires changing Q in the fused layer's worker/stream, keeping K/V, norm/RoPE
and the execution's packets, and proving consumption in the runlist. The
isolated operator does not change the model's Q4NX decode. Procedure and limits
in [P3-decode.md](P3-decode.md).

## Isolated M=1 approved — cost profile prepared

`artifacts/p3/decode/gemv-20261204T162238.654892Z/result.json` has
`isolated_M1_GEMV_pass`, `hardware_dispatch: true`. Eight synthetic and nine
Gemma probes passed, including one-hot at the K255/K256 edges, zeros,
swapping/restoring weights and the real prefill row. All match the SDK control
and the 64-partial host model bit for bit. The persisted capture passed the CPU
reference and the SDK's original bound again.

The images/instructions, pinned sources, payloads and the 120 dispatch samples
were checked in `artifacts/p3/decode/gemv-decision.json`. The sources from
before the controls were added were preserved in
`artifacts/p3/decode/validated-m1-sources/`. Gemma had an IQ2 median of
1,291.547 µs against 191.588 µs for the BF16 control: 6.74 times the time. On
the synthetic case, 130.573 µs against 95.187 µs. That is three rounds of ten
calls, in one session; they do not translate directly into tokens/s.

Decision: M=1 correctness approved; diagnose the costs before choosing
optimization/integration. The engine's decode is still Q4NX. The isolated
comparison does not demonstrate RAM savings or a model speed gain.

The transfer/decode-only/MAC-only modes were added to the same schedule and
compiled in both cases. Build
`artifacts/p3/decode/gemv-20261204T162532.652741Z/result.json` has
`compile_pass`, without dispatch. All keep 17 tasks, the A/IQ2/C ABI and 98,816
local bytes declared in the array. The audit `profile-build-audit.json` confirms
the calls kept in the IR. The 94 host tests passed. The NPU test waited for
`bash scripts/start-p3-decode.sh --profile`. These diagnostics return zeros and
are not projections; their times must not be subtracted as additive components
of the full cost.

## M=1 profile approved — decoder candidates compiled

Run `artifacts/p3/decode/gemv-20261204T163122.320707Z/result.json` has
`isolated_M1_GEMV_pass`, `profile_diagnostics: true` and confirmed NPU
dispatch. The 17 full probes passed again and the six diagnostic modes wrote
zeros over the NaN sentinel, including swapping A and repetition after the
measurements. Consolidation with the 300 samples and verified sources:
`artifacts/p3/decode/profile-decision.json`.

For Gemma, full 1,286.627 µs, decode-only 1,178.576 µs, MAC-only 209.135 µs and
transfer 108.748 µs. Expanded BF16 SDK: 192.358 µs. These are not additive
components. Decode-only being close to full points to unpacking as the first
target, without isolating a specific instruction.

unrolled66 (unrolling the four selectors) and aligned68 (the same unrolling and
two zero bytes per block for aligned word loads) were prepared. The IQ2 values
and the MAC's arithmetic do not change. The host reference checked 40,108,032
weights per candidate against GGML, including the whole Gemma tensor. The 100
host tests passed. Compilation:
`artifacts/p3/decode/gemv-20261204T163716.805913Z/result.json`, `compile_pass`,
without dispatch. The aligned one adds 24 KiB to the Gemma payload and 32 bytes
of local FIFO per core. No time gain was claimed before the run. Next command:
`bash scripts/start-p3-decode-fast.sh`.

## Candidates approved — unrolled66 selected for M=1 integration

`artifacts/p3/decode/gemv-20261204T164030.671249Z/result.json` passed with
`decoder_comparison: true` and real dispatch. Each candidate matched the SDK bit
for bit on the eight synthetic and nine Gemma probes, including zeros, one-hot,
zero scale and restoration. The host model also matched. The consolidation
`artifacts/p3/decode/fast-decision.json` checks hashes, the reversible cache, the
CPU capture and the 240 dispatch samples. The sources are preserved in
`validated-fast-sources/`.

| Full projection | Synthetic | Gemma Q |
| --- | ---: | ---: |
| Original GGML66 | 132.021 µs | 1,286.461 µs |
| unrolled66 | 130.098 µs | 1,087.937 µs |
| aligned68 | 130.959 µs | 1,074.592 µs |
| Expanded BF16 control | 97.447 µs | 191.608 µs |

unrolled66 was selected for the next integration: 15.43% less time on the real
case, keeping the 811,008-byte payload and the 12,352-byte local budget per core.
aligned68 adds 3.03% to the cache and improves a further 1.23% on the real case
in that session; not promoted. On the synthetic case, small differences relative
to the spread do not justify a strong conclusion. The benchmark keeps the
original decoder as a control, without implicitly changing its default.

The result is for one isolated projection and one session. unrolled66 is still
5.68 times slower than the expanded control; it is not a model tokens/s
improvement. The next milestone is the mixed IQ2 Q/Q4NX KV contract and replacing
the fused layer's internal projection, with the Q output consumed before
norm/RoPE. Full P3.5 remains pending.

## Fused layer prepared — compilation and CPU reference approved

`artifacts/p3/layer/fused-20261204T170003.753212Z/result.json` has
`compile_pass` and `hardware_dispatch: false`. The mixed array reuses the whole
DecodeLayer, replacing the projection kernel to consume IQ2 Q explicitly marked
in transport frames. The other formats use Q4NX. The stores/packets, other
stages and runtime are the SDK's. ABI, images/IR, 16 projection units, 64 call
sites and 16 scratch buffers of 13,120 bytes were checked. It is not total local
memory.

The CPU reference swaps only the Q product marked as IQ2, using the GGML oracle
and the 64-partial model; the installed SDK is not modified.
`artifacts/p3/layer/host-reference.json` proves the round trip, the output's
sensitivity to real/zero Q and unchanged K/V in the reference. The 105 tests
passed, including headers/padding, the order of consumer pairs, the hybrid
reference and official criteria pinned by Git blob.

The NPU test requires Q4NX passthrough identical to the SDK, x/KV references
within the original limits and identical K/V when only Q changes, plus zero-Q
and restoration. Contexts 37/511/512/700 cover the start and the wrap of the
window. The Q tensor is real Gemma; the other weights/inputs are synthetic with
attention markers. The bridge keeps 5,120-byte Q4NX frames, with 2,112 useful IQ2
bytes per frame; it does not demonstrate RAM savings or tokens/s. It is not yet
wired to the server. Run `bash scripts/start-p3-layer.sh`; details in
[P3-layer.md](P3-layer.md).

## IQ2 layer approved on the NPU; engine bundle compiled

`artifacts/p3/layer/fused-20261204T170845.975682Z/result.json` has
`isolated_fused_IQ2_Q_layer_pass`, confirmed dispatch and 20 checks at contexts
37/511/512/700. The Q4NX passthrough was bit-identical to the SDK. K/V did not
change when only Q changed, zeroing Q changed x and restoring it repeated the
bits. With the real Q, the largest relative x L2 was 0.004049, within the
original 0.01 limit; K/V exact against the CPU. The consolidation
`artifacts/p3/layer/layer-decision.json` verified sources/images/IR and
recomputed the reference for the four captures. It approves the isolated layer,
with a real Q and the rest synthetic; no RAM savings demonstrated.

The next bundle is in `artifacts/p3/engine-bridge/bundle/`. `build.json` has
`extension_built`, without dispatch. Four layer types share the mixed image and
use their own matching generators. The engine's buffers/indices stay original,
including the shared KV. A copy of the translation unit gets only two
observations: after the embedding and after the layers' wait. The installed SDK
was not edited. P0, the original layer image and the prefill extension kept
their hashes. The 110 host tests passed, including isolation of the CMake cache
and the real padding of the decode x (8,192 elements, 4,608 semantic).

Next: `bash scripts/start-p35-engine.sh`. That test still uses Q4NX in both
arms, requires text/tokens/top 5 within the baseline repeat and real runlist
completions, and captures real decode inputs. Only after compatibility is IQ2 Q
injected into an exclusive copy for decode; the same original proj_weights also
feeds prefill and must not be marked in place. There is no IQ2 approval in the
server at this step. Details in [P35-engine.md](P35-engine.md).

## Engine finished generating; numerical difference under investigation

After fixing the type adapter, `run-20261204T202618.139763Z` finished warmup and
ten generations: 341 confirmed decode steps and a real capture of layer 0. All
32 tokens matched in every pair. Logprobs and some top-5 sets differed: maxima of
0.010400772 for the selected token and 2.0 among common alternatives, against
zero in the baseline repeat. The integration failed under the original
criterion; no performance gain is approved and the decode weights are still
Q4NX.

The original/standard IRON/modified array diagnosis uses the same real buffers,
two independent runs per implementation and the official CPU-reference limits.
Compilation, three transactions and a finite CPU result were verified in
`diagnosis-20261204T203338.837967Z`; it still had to run on the NPU with
`scripts/start-p35-diagnose.sh`. The 113 host tests passed, including keeping the
failure details and comparing BF16 bits. See [P35-engine.md](P35-engine.md) for
the command.

## Replay of the real layer 0 approved bit for bit

`artifacts/p3/engine-bridge/diagnosis-20261204T203814.767079Z/result.json`
recorded six completed dispatches. The original FastFlowLM, standard IRON and
the mixed array gave the same x/KV bit for bit in both repeats and against the
CPU. The outputs were reread and their hashes checked; 1,536 elements of x and
512 of KV actually changed relative to the input. It does not yet explain the
whole model's failure.

The next diagnosis uses a separate `engine-shadow` bundle and private buffers to
compare the 35 layers and the shared caches for up to four steps of Trial 1. If
the layers are exact, it compares their results with the real runlist. The
first difference saves its inputs/outputs. The 117 host tests passed. Command:
`bash scripts/start-p35-shadow.sh`. Native run pending; the model's decode stays
Q4NX and the engine's acceptance remains failed.

## Difference located at an RMS numerical boundary

`engine-shadow/run-20261204T211421.908484Z` confirmed 135 dispatches and located
the first divergence at layer 9/global, context 84, second step. The whole first
step, including the runlist, and layers 0–8 of the second step were exact.
Standard IRON and mixed gave the same result; the original matched the
recomputed CPU bit for bit. The relative x L2 of IRON/mixed is 0.012732746,
above 0.01.

In the CPU simulation, changing a single element of the initial normalization by
one BF16 step reproduces all of IRON's x/KV. This guides the next measurement;
it is not a fix applied to the activations nor a new tolerance. The isolated RMS
test and the layer replay with an experimental variant compiled, with 121 host
tests passing. Run the RMS command in [P35-engine.md](P35-engine.md). No IQ2
decode of the model is approved.

## RMS fix confirmed on the NPU

`rms-boundary/run-20261204T220623.601887Z` confirmed the one-BF16-step
difference at element 712 and removed it with the fixed expression, keeping the
RMS factor. The whole fixed layer gave exact x/KV against the CPU and the
original in both repeats; the controls reproduced the failure. The full outputs
were rechecked bit for bit. The decision is in
`artifacts/p3/rms-boundary/decision.json`.

The next bundle is `artifacts/p3/engine-rms`, separate from the earlier ones.
`bash scripts/start-p35-rms-engine.sh` reuses the completed baseline and compares
ten 32-token generations with the original numerical criteria. The 123 host
tests passed. Full engine correctness remains pending; IQ2 decode of the model
and global RAM reduction are not demonstrated.

## Engine with the RMS fix: same generation, remaining divergences

`engine-rms/run-20261204T221956.586173Z` completed 341 steps and ten generations,
with the same 320 tokens. The maximum logprob deviation of the selected token
went from 0.010400772 to 0.0003261566. Eight pairs have those logprobs exact and
eight keep the top-5 sets, but only Trial 5 passed the full criterion. The
remaining probabilities still fail the engine.

`scripts/start-p35-rms-shadow.sh` prepares the direct diagnosis between the
original and the fixed version, on Trial 6 and four steps. The first difference
observed in that case is already at the fifth token. The bundle is separate,
keeps the earlier ones and keeps bit equality. It compiled and the 125 host tests
passed; dispatch pending. No whole IQ2 model, global RAM savings or valid speed
comparison.
