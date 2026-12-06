# P3.5 — Wiring the decode array into the engine

The SWA layer with IQ2 Q passed on the NPU in 20 checks at contexts
37/511/512/700. The next validation uses the real engine, initially with all
weights Q4NX, to check the four layer types and generators before injecting IQ2
into the model.

## Running

```bash
bash scripts/start-p35-engine.sh
```

The command checks/rebuilds the bundle and runs two sequential servers, both
owned by the collector and shut down at the end:

1. P0 baseline, ten requests, warmup and a repeat of the first.
2. Candidate with the mixed decode array, same requests and weights.

It is **Q4NX passthrough**: the candidate contains the IQ2 decoder, but the
model's weights do not have IQ2 frames yet. Prefill stays P0 in both arms. The
expected result is `engine_decode_passthrough_pass` in
`artifacts/p3/engine-bridge/run-*/result.json`. It does not approve IQ2 decode.

### Repeating the candidate after the adapter fix

Attempt `run-20261204T173512.429066Z` completed the baseline, but the candidate
failed before capturing the first decode input. The adapter had swapped
SWA/global and their skip types, and the capture required code 1 for SWA, while
the real enum uses 0. Both failures were fixed. The following attempt finished
generating but failed the numerical comparison, as described below. Diagnosis:
`artifacts/p3/engine-bridge/type-dispatch-fix.json`.

There is no need to repeat the approved baseline:

```bash
bash scripts/start-p35-engine.sh --reuse-baseline \
  artifacts/p3/engine-bridge/run-20261204T173512.429066Z/baseline
```

The collector checks completion, version, parameters, library and the repeat of
that baseline before reusing it through a read-only link. It still requires
equal payloads and weight hashes between the two arms. It does not change the
numerical criteria and does not turn times from different sessions into a
valid performance comparison. Without the option, it redoes both arms.

### Candidate finished; numerical comparison failed

`run-20261204T202618.139763Z` completed warmup and ten requests. There were 341
decode steps confirmed by the runlist and a real capture of layer 0 at context
83. In all ten pairs, text, reasoning and all 32 tokens matched. However, only
two pairs kept all top-5 sets; the largest difference in the selected logprob
was 0.010400772 and in the common alternatives 2.0. The baseline repeat had zero
difference on both indicators. This fails the original criterion. The source was
not yet located; the difference is not automatically attributed to IQ2
quantization, since both models are still entirely Q4NX in decode.

The collector now saves the ten numerical results and the failing indices even
when it raises an error, and records dispatch/capture before the comparison.
The old report is not rewritten. The additional analysis in
`artifacts/p3/engine-bridge/diagnosis-20261204T203338.837967Z/result.json`
confirms completion and capture, without approving the engine.

The next command avoids repeating the whole model:

```bash
bash scripts/start-p35-diagnose.sh \
  artifacts/p3/engine-bridge/run-20261204T202618.139763Z
```

It reapplies the five captured buffers to FastFlowLM's original layer, IRON's
standard DecodeLayer and the modified array. Each implementation runs twice, in
independent processes and with fresh buffers. All use context 83 and max_l
4096; the original generator gets L=84, as in the engine, and the IRON
generators get context_len=83 and add one internally. The layer's CPU reference
was computed and is finite.

The full x/KV outputs are kept, compared bit for bit across the three paths and
against the layer's official limits, without widening those limits. A numerical
error stays in the report with the outputs for analysis. This replay
investigates only the first SWA layer; even an exact result does not approve
the other layers or the full engine. No IQ2 weight is injected by this
diagnosis.

### Layer 0 exact; compare the whole chain

`diagnosis-20261204T203814.767079Z/result.json` confirmed the six dispatches.
The whole x (8,192 elements) and the whole KV (262,144 elements) were
bit-identical across original, standard IRON and the mixed array, in both
repeats. They also matched the CPU reference bit for bit. 1,536 elements of x
and 512 of KV changed relative to the input; it was not an empty operation. The
approval covers only this layer/input.

The first numerical difference of the old warmup appears at token 8; in Trial 1
it appears within the first five tokens. The next test investigates Trial 1,
after a short warmup, for up to four decode steps:

```bash
bash scripts/start-p35-shadow.sh
```

It creates a separate bundle in `artifacts/p3/engine-shadow/bundle/`, keeping
the P0, prefill and previous candidate libraries. Each step clones the model's
x and KV caches. For each layer, original/IRON/mixed get identical copies of
x/KV and the real Q4NX weights; the original output feeds the diagnosis's next
layer. Shared caches keep the original indices (SWA 13, global 14). The four
types are covered, including global and both skips. The real x/KV buffers are
not used as the output of these private dispatches.

If a layer differs, it saves the first complete input, the three pairs of x/KV
outputs, type, index, cache, token and context. If all layers match, it compares
x and all final private caches with the real mixed runlist after the wait and
before the LM head. That separates a per-layer computation difference from a
runlist integration difference.

The server does one warmup and one measured five-token request, both with the
collector's prompt. Observation ignores the warmup; the old initial capture, if
present, is still from the warmup. The collector requires Trial 1,
layers/types/caches in order, three completed dispatches per layer, consistent
bit comparisons and all caches in the final comparison. A difference is a
diagnosis result, not an engine approval. If there is no difference, it must
complete the four steps. This still does not cover ten long generations nor
authorize IQ2 in decode.

Attempt `engine-shadow/run-20261204T210707.991758Z` stopped in the parser before
opening the server: the common collector required ten iterations. Now the shadow
caller explicitly requests `diagnostic_only=True` through the Python API,
allowing one iteration with a report marked as diagnostic and without validity
as a performance comparison. The normal CLI still requires ten iterations;
minimum context, positive count and numerical criteria remain. The regression
test walks the real shadow → collector → parser call up to the device check,
with that check mocked.

### First difference: layer 9/global at the second step

`engine-shadow/run-20261204T211421.908484Z/result.json` completed 135 private
dispatches. All 35 layers at context 83 were exact, as were x and the fifteen
final caches of the real runlist. At context 84, layers 0–8 stayed exact. Layer
9/global was the first to diverge: standard IRON and the mixed array matched
each other; both differed from the original in 1,312 elements of x and 240 of
the new KV. Inputs and the three pairs of outputs are in
`shadow/first-layer-difference/`.

The recomputed CPU reference matched the original bit for bit. IRON and mixed
had a relative x L2 of 0.012732746, above the official 0.01 limit; K 0.001110183
and V 0.001896799 stayed below 0.002. No limit was changed.

A counterfactual CPU analysis changes only element 712 of the first
normalization from 0.173828125 to 0.1748046875 (bits 15922 → 15923). That
single change reproduces exactly all the x and KV recorded by IRON/mixed. The
candidates came from small perturbations of the RMS factor, without a fixed
index in the implementation. This does not measure the NPU's real intermediate
nor yet prove which operation rounded differently. The analysis uses private
copies of the CPU functions; the reference, the weights and the inputs sent to
the NPU do not get this change.

The next command is:

```bash
bash scripts/start-p35-rms.sh \
  artifacts/p3/engine-shadow/run-20261204T211421.908484Z
```

It measures the first normalization in two isolated operators and reapplies the
captured layer with standard IRON, the current mixed array and an experimental
variant. The variant changes the RMS weighted-multiplication expression in the
residual kernel; it keeps the RMS scale, ABI and layer flow. It does not replace
the accepted operator nor the engine bundles. The installed header is checked by
hash and stays intact.

There are two runs per operator, ten dispatches. The BF16 outputs and the fp32
RMS factor are kept, as are the layer's complete x/KV. The replay also checks
whether the controls reproduce the result recorded inside the engine. The
capture has a physical x larger than the operator: it only allows removing
padding verified as zero; it validates shapes/padding during preparation,
before dispatching. The original CPU reference and the original's bits remain
the target. Five operators compiled in
`artifacts/p3/rms-boundary/run-20261204T212840.740230Z`; the 121 host tests
passed. The experimental hypothesis still had to be tested on the NPU.

### RMS fixed on the NPU; validate the full engine

`artifacts/p3/rms-boundary/run-20261204T220623.601887Z/result.json` completed
the ten dispatches. The SDK measurement showed exactly one divergent
intermediate, index 712: bits 15923 against the CPU's 15922. The fixed
expression removed that difference in both tests. The fp32 RMS factor was
identical in both implementations (bits 1058536602). The replay of the full
fixed layer gave x/KV bit-identical to the CPU and to the original in both
repeats. The SDK/mixed controls reproduced the earlier differences of 1,312 x
elements and 240 KV, with x error above the official limit. The outputs were
reread and compared independently; consolidation in
`artifacts/p3/rms-boundary/decision.json`.

The next command is:

```bash
bash scripts/start-p35-rms-engine.sh
```

It creates `artifacts/p3/engine-rms/bundle/` with the same hooks and generators
as the adapter, using `ExperimentalRMSLayer` for each type. Compilation requires
the native validation, intact hashes of its sources and the same image validated
in the capture. P0, prefill, the old candidate and the shadow bundle are checked
by hash and preserved. The installed SDK is not changed.

The collector gets `--build-root artifacts/p3/engine-rms` and reuses the
baseline in `engine-bridge/run-20261204T173512.429066Z/baseline`. It checks the
identity of weights, payloads and library; runs warmup and ten 32-token
requests, with context 2048 and the same seed/temperature. Text, tokens and top
5 must match, and logprobs cannot exceed the variation observed in the baseline
repeat (zero). The report saves the RMS variant and the selected build's
snapshot. Reusing the baseline serves the numerical comparison; times across
sessions remain invalid as a performance comparison. The 123 host tests passed.

This fix, validated on one layer, does not yet approve the full engine, does not
inject IQ2 weights and does not demonstrate global RAM savings.

### Engine result with the RMS fix: better, still failing

`engine-rms/run-20261204T221956.586173Z/result.json` confirmed 341 decode steps
and the ten generations. All 320 measured tokens matched. The largest selected
logprob difference dropped from 0.010400772 to 0.0003261566; eight pairs had
that logprob exact. The top-5 sets matched in eight of the ten pairs, against
two in the previous version. Only Trial 5 passed entirely. Differences in the
alternatives' probabilities still fail nine pairs; the largest deviation among
common alternatives was 1.625. The criterion was not loosened (the baseline
repeat still has zero variation).

In Trial 6 the first remaining difference already appears at token index 4
(the fifth token). The next test uses that short case:

```bash
bash scripts/start-p35-rms-shadow.sh
```

The `engine-rms-shadow` bundle uses the same fixed image approved in the RMS
replay. It runs a warmup and six five-token requests, observing only the four
decode steps of the sixth measured request. Each layer gets identical private
copies, comparing the original FastFlowLM with the RMS-fixed candidate. Standard
IRON, whose error was already measured, is not an equality target in this
variant; its earlier result stays preserved. The required equality with the
original is still bitwise.

If there is a difference, it saves the input and the original/fixed outputs of
the first diverging layer. If all layers match, it compares x and all caches
with the real runlist. The report records trial, step limit, RMS variant, set of
implementations and counts; the collector validates them against the requested
build. The old three-implementation mode stays available. The 125 host tests
passed. Compilation ready; native run of this diagnosis pending.

### Last diagnosis and the shift in priority to the loader

`engine-rms-shadow/run-20261204T224256.305690Z` completed 214 dispatches. The
first three steps and their runlists were exact. At the fourth step, context 86,
layer 1/SWA differed in 955 elements of x; KV stayed exact. Recomputing on the
CPU, the fixed candidate matches bit for bit; the original has a relative x L2
of 0.002122743, within the official 0.01 limit. Both pass this layer test. This
does not approve the engine's strict comparison, whose failure stays recorded.

Following the reaffirmed priority, the main work moves to compact weights and
real memory savings during inference (P4). Correctness remains necessary
against the GGML/dtype reference and the appropriate numerical limits; bit
equality with another implementation is not the only indicator. The captured
layer does not demonstrate the quality of a whole model, full IQ2 execution or
global RAM savings. Speed is optimized after the first functional integration.

Compilation only:

```bash
.venv/bin/python scripts/build-p35-engine.py
```

## Image, sequences and the engine copy

Global/SWA/global-skip/SWA-skip share the same mixed array, with their own
context_len/max_l generators. Image and generators come from the same compiled
operators. All runs use the context the engine registers as `layer.xclbin`,
without mixing contexts in the runlist.

The engine's enum is a mask: SWA=0, global=1, SWA-skip=2, global-skip=3. It does
not follow LayerType's iteration order in Python. The adapter now selects the
generators by name, with a C++ test using the SDK's real enum and a
static_assert when compiling the extension. Errors in run creation, immediate
dispatch and capture are recorded with the stage and message before propagating
the error to the server.

The hooks cover runlist creation, immediate dispatch and token-by-token prefill.
This collector requires the current host's runlist path; the other paths are
not approved just because they compiled. The shared KV indices are the original
ones. The preload keeps the SDK's empty sequence.

The bundle lives in `artifacts/p3/engine-bridge/bundle/`. The P0 library, the
original layer image and the IQ2 prefill library are checked before/after and
preserved. The CMake cache is reused. A hook guarded by the normal or diagnostic
header replaces only one translation unit with the project's copy. A test
reconfigures the same cache with another header to check that this swap does not
leak into P0 builds.

The copy of `gemma4e_npu.cpp` has only two added lines: an observation after the
embedding and an observation after the layers' wait, before the LM head. The
installed original keeps its hash. These two lines do not change computation or
operation order. The swap is exclusive to the extension.

## Acceptance and capture

Ten pairs are required with the same payloads, model, context, seed,
temperature, output limit and weight hashes. The correct libraries must be
mapped. Text, tokens and top-5 sets must match; logprob differences cannot
exceed those observed when repeating the same request in the baseline. There is
no new tolerance for the candidate.

The post-wait observation records `DECODE_DONE` after the layers complete, with
a consecutive count, context and completed state. The collector checks that
count against the generated tokens. Generation must finish.

On the first real decode call, after the token's embedding, x,
proj/rms/rope_rms of layer 0 and its KV are captured before the layers. These
are real model/generation data, not a prefill row or a synthetic fixture. The
manifest records context, token, sizes and hashes. The engine's x has 8,192
elements because of padding; the first 4,608 are semantic. This contract has a
regression test, with no silent truncation. The collector also requires a finite
CPU lookup in the captured layout.

The capture is of inputs. No claim is made of capturing layer 0's internal
output in the engine. This data will be used to validate the IQ2 bridge with the
other real weights and activations.

## Status and next step

`artifacts/p3/engine-bridge/build.json` has `extension_built` and
`hardware_dispatch: false`. The four types share one image and the library
compiled with their generators. The three protected artifacts kept their hashes.
The 125 host tests passed. The fixed candidate finished generating and failed
the numerical comparison. The triple diagnosis of layer 0 passed on the NPU,
exact even against the CPU. The separate per-layer/runlist extension found the
first divergence at layer 9/global, second step. The RMS measurement confirmed
the intermediate and the fixed expression passed on the captured layer, with
exact x/KV. The engine with that fix finished ten generations with the same
tokens, but still failed probabilities/top 5. The diagnosis of the first
remaining error, with the fixed image and the original as a direct target, is
prepared.

Times/memory include the validation and the initial capture; they do not
demonstrate a production gain. Both arms use Q4NX. The approved isolated IQ2
layer stays in `artifacts/p3/layer/layer-decision.json`.

After compatibility, the IQ2 step must keep one distinction: `proj_weights[0]`
also feeds the Q4NX prefill dequant. Do not mark those bytes in place, because
that would break prefill. Prepare an exclusive copy for layer 0's decode, mark
only Q in it and pass it to that dispatch, keeping the original for prefill.
That copy and the old frames do not yet save RAM. The compact loader and the
whole IQ2 model remain in P4.
