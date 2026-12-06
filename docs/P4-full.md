# P4 — First whole-GGUF-model route

The next test uses all the weights of the Gemma E2B text model from the pinned
GGUF, including the projections, the per-layer path and the head. The
extension passed the native text smoke test: two requests with four tokens each
and eight complete traversals of the 35 layers. Quality of useful answers and
practical speed are still pending.

```bash
bash scripts/start-p4-full.sh
```

The command does not download models nor rebuild the toolchain. It first checks
the hashes of the library, sources, assets and GGUF; then it starts its own
server, runs two short requests and shuts that server down. The test has a
warmup and one measured request of up to four tokens each. To ask for more text
later, there is `--tokens 16`.

## Implementation

- The shared mmap preserves IQ2_XXS, Q2_K, Q4_K, Q5_K, BF16 and F32. The
  embeddings keep using the already-approved Q5_K integration.
- A single NPU decoder handles the four quantized matrix formats, in batches of
  4,096 blocks on eight cores. The host reference was compared with GGML's
  original functions and samples of the 317 quantized tensors.
- One matrix at a time is unpacked on the NPU and arranged in the BF16 layout
  that the SDK's existing GEMM consumes. The weight workspace is 36 MiB;
  activations, output and transport add roughly another 26.7 MiB. This is a
  temporary expansion per projection, not full local fusion.
- The old persistent allocations of Q4NX projections, PLI and head are
  replaced by small placeholders, with no Q4NX weight values. The five old
  prefill expansions also stop reserving their full matrices. The new path uses
  the shared workspace.
- The head reads the Q5_K table in tiles of 8,192 rows. It does not expand the
  whole vocabulary matrix. The embedding scale is not applied in the head.
- Attention, causal masks, RoPE, KV cache, residual and normalizations reuse
  the SDK's prefill. The first decode implementation uses that same path with a
  one-token input. It may be slow; optimizing decode comes after functional
  validation.

The norm and layer-scale data also come from the GGUF. The frontend still uses
the catalog/config and opens the existing Q4NX header because the SDK API
requires it. The method that loaded Q4NX values was replaced; it loads the GGUF
norms and initializes the new path. This catalog/header dependency is a
packaging limitation to remove later. This experimental version accepts text;
images and audio are rejected.

## Automatic validation inside the test

Before generating text, the engine runs the decoder on the NPU over a batch with
samples of the four formats and compares the BF16 bits with the reference. It
then runs eleven multiplications with basis inputs at the real projection
sizes, checking IQ2, Q2_K, Q4_K, Q5_K and BF16 against GGML. Those inputs select
two different columns of the matrices, checking the GEMM layout and the
crossing between K256 blocks. Non-zero BF16 values must match bit for bit; the
two signs of zero are equivalent in the sum.

In the first native run (`run-20261205T185305.423141Z`), the full decoder
passed and the first IQ2 multiplication failed. The original result stays
failed. The following revision selects the SDK's highest-precision BF16 GEMM
and uses the real matrix sizes instead of N64. The weight arrangement was
checked byte by byte against the whole BF16 tensor
`model.per_layer_model_proj.weight_prefill` of the SDK checkpoint. That still
does not confirm the cause of the earlier divergence: that test's output was
not captured. The revision passed on the NPU in the run below.

If a new divergence appears, the engine writes the input, weights, expected
output, computed output and first differing index to `run-*/diagnostic/`. The
test keeps requiring correctness before attempting generation.

The collector requires the correct library mapped, both self-tests passing,
complete traversals of the 35 layers for each generated logit and use of the
one-token path after prefill. It records output, logprobs, RSS/PSS/swap and
per-layer progress. Passing this smoke test does not approve quality or speed.

Assets, copied sources and the library live in `artifacts/p4/full-model/`.
The build and the test preserve the previous bundles, including the embeddings
experiment that demonstrated the RAM reduction. Run evidence goes in
`artifacts/p4/full-model/run-*/result.json`.

To rebuild the extension from the verified local GGUF:

```bash
.venv/bin/python scripts/build-p4-full.py
```

## Native result of 2026-12-05

Run: `artifacts/p4/full-model/run-20261205T190753.621602Z/result.json`.
Decision: `artifacts/p4/full-model/decision.json`.

The mixed decoder, the eleven basis multiplications at real sizes and eight
traversals of the 35 layers passed. There were 2,475 NPU projection calls and
17,840 unpacking batches, including the self-tests. Library, assets, sources and
previous artifacts were checked by hash.

| Measurement of this smoke test | Result |
| --- | ---: |
| Tokens generated | 8, four per request |
| Sampled peak PSS | 1,556,345 KiB, 1.48 GiB |
| Peak process swap | 0 |
| TTFT of the measured request | 13.21 s |
| Decode reported by FLM | 0.101 tok/s |

Both outputs contain only the opening of a Python block and `def`. This proves
complete prefill/decode execution, but not yet a correct or useful answer. RAM
was measured on a short generation with one-second sampling; no paired
comparison of the whole GGUF against the earlier baseline was made, whose
prompt and generation length were different.

The first functional path was approved within this scope. It still repeats
unpacking and GEMMs padded to 512 rows to generate one token. The next work is
to replace this decode with GEMV consumers of the same compact weights and
validate a complete short answer against the same GGUF.
