# P3.5 — IQ2 in token generation

P3.4 passed for a prefill Q in the real engine. Decode uses another execution:
one whole fused layer per token. The M=1 operator passed in isolation on the
NPU in `artifacts/p3/decode/gemv-20261204T162238.654892Z/result.json`, with
`isolated_M1_GEMV_pass` and `hardware_dispatch: true`. It does not replace the
model's decode at this step. The initial compilation is recorded in
`artifacts/p3/decode/gemv-20261204T161227.917620Z/result.json`, status
`compile_pass`, `hardware_dispatch: false`.

Eight synthetic and nine Gemma probes matched the SDK and the host model of 64
partials bit for bit. Captures, sources, images, instructions and the 120
dispatch samples were checked in the consolidation
`artifacts/p3/decode/gemv-decision.json`. The validated sources were preserved
in `artifacts/p3/decode/validated-m1-sources/` before the diagnostic additions.

| Case | Full IQ2 | Expanded BF16 SDK control |
| --- | ---: | ---: |
| Synthetic K512/N128 | 0.131 ms | 0.095 ms |
| Gemma Q K1536/N2048 | 1.292 ms | 0.192 ms |

These are medians of three rounds of ten calls in one session. The real IQ2
took 6.74 times the time of the control with already-expanded weights. It is
not a tokens/s comparison with the Q4NX model. Correctness allows continuing,
but there is no speed advantage yet. The later profile below pointed to the
decoder as the first optimization target.

## Reproducing the comparison

In the host terminal:

```bash
bash scripts/start-p3-decode-fast.sh
```

Reuses the Gemma tensor already acquired in P3.4 and its activation capture; it
does not download another model nor start the FastFlowLM server. The real case
is K1536/N2048, layer 0's Q, with M=1. The synthetic control is K512/N128.
Results go in `artifacts/p3/decode/gemv-*/result.json`. Only
`isolated_M1_GEMV_pass` with `hardware_dispatch: true` approves this isolated
proof. `compile_pass` and `host_contract_pass` do not.

This command compares the current, unrolled66 and aligned68 decoders. To repeat
only the original full test: `bash scripts/start-p3-decode.sh`. To repeat the
profile: add `--profile` to the original command. Without hardware, compile the
variants:

```bash
bash scripts/start-p3-decode-fast.sh --compile-only
```

## Operator and criteria

The native ABI has A[K] in BF16, compact IQ2 weights and C[N] in BF16. There are
no extra padding M rows nor an expanded weight matrix in DDR. The compact cache
keeps the reversible layout `n8k256-ggml66-v1`.

Eight cores receive groups of eight outputs. Each n8/K256 IQ2 block becomes
4,096 local BF16 bytes, consumed immediately by a matrix-vector product.
Accumulation keeps 64 FP32 partials per output over all of K; only the last
slice reduces and rounds to BF16/RNE. This path uses BF16 directly, without the
prefill's BFP conversion. It is therefore a different arithmetic contract,
explicitly compared with the pinned SDK's BF16 `mv`.

The independent control runs `aie.iron.kernels.mv`, row-major, `vec_size=64`,
over the same IQ2 weights dequantized by the GGML oracle. It receives expanded
BF16 only for validation. The proof requires bit equality with this control and
the SDK's original numerical budget, without widening. The generic tolerance of
that `mv` is rtol=0.05/atol=0.5; it does not replace the bit-equality
requirement. A host model of 64 partials and halving reduction gives additional
diagnosis, without claiming full emulation of the AIE's FP32 arithmetic.

The probes include random A, zeros, one-hot at 0/255/256/K−1, swapping the
weights for zero scales and restoring them. For Gemma, they also use the first
row captured in the approved prefill. That is a real activation, but **not a
decode capture**. The benchmark happens after correctness, in three rounds of
ten calls, alternating the order with a fixed seed. The output is rechecked
after each round. The primary times are real HRX dispatch; the empty
calibration is not a correctness criterion.

## Compiled memory and DMA

In both shapes, each core declares 8,256 bytes of FIFO/scratch plus a 4,096
data reservation: 12,352 bytes, 98,816 across the eight cores. The compiler
measured a stack of 1,408 bytes per core; code, stack, alignment and runtime
are outside that declared total. Scratch does not grow with K/N.

There are 17 DMA tasks in one group: one shared A, eight IQ2 and eight C, all
awaited and released. For Gemma, the program reads 98,304 bytes of A and 811,008
of IQ2 and writes 4,096 of C per call. These are payloads, not memory actually
reserved by the runtime. A repeats along the N dimension. The control keeps all
of A on the core and reads expanded BF16 weights; time differences between them
include these different schedules.

## Diagnosis on the NPU

Besides the full projection and the SDK, `--profile` adds:

- `transfer`: consumes the same A/IQ2 FIFOs and writes zeros, without
  decode/MAC.
- `decode_only`: unpacks IQ2 to local BF16 and writes zeros, without MAC.
- `mac_only`: computes with zeroed local BF16 weights, consuming the IQ2 stream
  without unpacking it. It must return zeros; it is not a real projection.

The modes keep the ABI, DMA payloads, 17 tasks and 12,352 declared bytes per
core. The IR audit checked each mode's kernel calls: decode and MAC in the full
one; only zero in transfer; decode and zero in decode-only; zero-weight
preparation and MAC in MAC-only. Evidence:
`artifacts/p3/decode/profile-build-audit.json`, compilation
`gemv-20261204T162532.652741Z/result.json`, without hardware dispatch. During
preparation, the 94 host tests passed. The later run
`artifacts/p3/decode/gemv-20261204T163122.320707Z/result.json` again approved
the 17 full probes and the six diagnostics in both shapes. The zero outputs and
the 300 timed samples were checked in `artifacts/p3/decode/profile-decision.json`,
with sources preserved in `validated-profile-sources/` before optimization.

| Mode | Synthetic K512/N128 | Gemma K1536/N2048 |
| --- | ---: | ---: |
| Full IQ2 | 0.131 ms | 1.287 ms |
| Expanded BF16 SDK | 0.098 ms | 0.192 ms |
| Transfers | 0.097 ms | 0.109 ms |
| Decode without MAC | 0.121 ms | 1.179 ms |
| MAC with zero local weights | 0.101 ms | 0.209 ms |

Before measuring, the controls must write zero over a buffer initialized with
NaNs and repeat the result with another input A. The full projection repeats all
the earlier probes. The five modes are measured in shuffled order in the same
three rounds. No weight processing rate is assigned to the modes that are not
projections.

Disabling parts changes overlap and FIFO pressure. The times are not additive
components: do not subtract modes to claim an exact decode or MAC time.
Decode-only staying close to the full one, while MAC-only and transfer stay
well below, makes the decoder the first target. This does not isolate which
decoder instruction costs the most.

## Approved decoder comparison

`start-p3-decode-fast.sh` keeps the 66-byte `vector` baseline and the SDK's
independent BF16 control. It adds two full projections:

- `unrolled66`: same GGML66 blocks; explicitly unrolls the loop of four
  grid/sign selectors, allowing the loads to be scheduled.
- `aligned68`: uses the same unrolling and adds two zero bytes after the FP16
  scale. The groups become aligned for 32-bit word loads. Indices and metadata
  are the original ones, without changing the quantization.

The candidates keep the FP32 MAC, its reduction, BF16/RNE, eight cores and 17
DMA tasks. The preparer changes the compact bytes once, in the cache, outside
the timed region. The aligned68 layout has 835,584 bytes for Gemma, against
811,008 for the original (+24 KiB, 3.03%). Its Q FIFO goes from 528 to 544
bytes; the declared total rises from 12,352 to 12,384 bytes per core (+32).
There is no expanded weight matrix in native inference. These payloads are not
equivalent to the RAM actually allocated.

The two C++ parsers were compared on the host with the GGML oracle on
40,108,032 weights each: all grid/sign/sub-scale combinations, all finite FP16
scales with the 16 sub-scales, random ones and the whole Gemma tensor. The BF16
bits match. Recovery of all original bytes and the DMA walks at the K/N limits
also passed. The 100 host tests passed. Evidence:
`artifacts/p3/decode/fast-host.json`.

The build `gemv-20261204T163716.805913Z/result.json` has `compile_pass`,
`hardware_dispatch: false`; both cases and candidates compiled. The later run
`artifacts/p3/decode/gemv-20261204T164030.671249Z/result.json` approved both
variants on the NPU. Each repeated the 17 probes with bit equality to the SDK
and the host model; the output was rechecked after every round. The 240
dispatch samples, sources, images/instructions, reversible cache and CPU
capture were checked in `artifacts/p3/decode/fast-decision.json`. The sources
were preserved in `validated-fast-sources/`.

| Full projection | Synthetic K512/N128 | Gemma K1536/N2048 |
| --- | ---: | ---: |
| Original decoder, GGML66 | 0.132 ms | 1.286 ms |
| unrolled66 | 0.130 ms | 1.088 ms |
| aligned68 | 0.131 ms | 1.075 ms |
| Expanded BF16 SDK | 0.097 ms | 0.192 ms |

Decision: use **unrolled66 in the next M=1 integration**. On the real case, the
time dropped 15.43% against the original, keeping 811,008 compact bytes and
12,352 declared local bytes per core. The per-round medians were 1.086 / 1.091
/ 1.086 ms, against the baseline's 1.289 / 1.285 / 1.283 ms. On the synthetic
case, the difference is small relative to the spread of the samples.

aligned68 cut a further 1.23% against unrolled66 in that session, for 3.03%
more cache and 32 local bytes per core. The small incremental gain in a single
session does not justify promoting it as the default for this memory work. It
stays available for other conditions. The benchmark default stays `vector`,
keeping the historical control; the choice for integration is recorded in the
decision.

The selected projection still takes 5.68 times the time of the expanded BF16
control. These times do not measure the whole model nor IQ2 decode inside the
engine; no global RAM, tokens/s or quality gain is claimed.

## Remaining integration

The audit in `artifacts/p3/decode/host-reference.json` pins the SDK hashes and
records the three paths: runlist without preemption (`*_layer_run`), immediate
dispatch with preemption (`*_layer`) and token-by-token prefill of short
prompts (`*_layer_mv`). The hooks work on the whole layer. `q_swa_proj` belongs
to chunked prefill and does not intercept this decode.

In `DecodeLayer`, `design.py::proj_core` goes through q/k/v, o, up/gate and down
on the same workers. `decode_proj_main.cc::proj_accumulate` consumes Q4NX; the
output moves through core pairs and packets to norm/RoPE/attention. After the
isolated approval, integrating IQ2 Q requires adapting the weight stream and
the fused layer's worker, keeping the input after RMS norm, keeping Q4NX K/V
and preserving the packet order before norm/RoPE. It must also be proven that
the runlist path really consumes that output. Merely calling a GEMV between two
layers does not replace the internal Q.

### Next integration contract

1. Add an explicit IQ2 format for layer 0's Q, keeping K/V and the other
   projections Q4NX. The current descriptor only distinguishes Q4NX from BF16;
   do not treat IQ2 bytes as if they were a valid Q4NX block.
2. Adapt the isolated operator's n8/K256 tiles to the `DecodeLayer`'s 16
   projection units, output bands and the pairs that form the packets. Check
   every weight walk and its offsets before dispatching.
3. Consume the activation produced by the layer's own RMS norm; deliver Q to
   the existing consumer before head norm/RoPE. Validate Q against an
   independent control with the same IQ2 weights, without requiring identity
   with the original Q4NX quantization's values.
4. Validate one fused layer and its effect on x/KV first; only then connect it
   to the engine bundle. The numerical contract is the already-approved BF16/RNE
   with 64 FP32 partials. A prefill capture does not replace a decode capture
   in the engine's acceptance.
5. Check actual consumption in the runlist and the per-layer selection. The
   immediate-with-preemption and short-prompt paths must keep their behavior or
   reject the configuration explicitly before dispatch, without silently
   running the wrong kernel.

Full P3.5, the whole IQ2 model, RAM savings, tokens/s and quality remain
pending. The isolated M=1 correctness, the profile and the decoder choice
passed; the next milestone is integrating the layer's internal projection.

That bridge has since been implemented and compiled: it keeps the SDK transport,
explicitly marks the IQ2 Q frames and reuses the layer's stages. The CPU
reference and the mixed layer's run on the NPU passed: 20 checks in four
contexts. The bundle to test engine compatibility in Q4NX mode also compiled,
with 110 host tests passing. Next command: `bash scripts/start-p35-engine.sh`.
Contracts in [P3-layer.md](P3-layer.md) and [P35-engine.md](P35-engine.md).
