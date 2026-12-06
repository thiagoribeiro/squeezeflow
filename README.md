# squeezeflow: 2-bit GGUF models on the AMD XDNA2 NPU

**Project page:** https://thiagoribeiro.github.io/squeezeflow/

squeezeflow runs `Gemma-4-E2B-it-IQ2_XXS.gguf` on the AMD XDNA2 NPU (Ryzen AI,
"Krackan") inside [FastFlowLM](https://github.com/FastFlowLM/FastFlowLM).

- **The weights stay compressed in RAM.** The NPU decodes each block when it
  uses it, and no expanded copy of the weights is ever made.
- **No precision is lost on the way.** The GGUF blocks are transcoded
  **losslessly** into a layout the NPU decodes efficiently, and every stage is
  checked against llama.cpp on the same GGUF file.
- **It is faster than the CPU.** The comparison is llama.cpp on the same
  machine.

FastFlowLM normally runs only its own Q4NX checkpoints. This project makes it run
a **2-bit GGUF** (IQ2_XXS, with Q2_K/Q4_K/Q5_K tensors).

Tested hardware: Ryzen AI 5 330 (NPU2 "Krackan", XDNA2), 16 GiB RAM, Linux.

## Results

Same GGUF (`san27079/Gemma-4-E2B-it-GGUF`, `Gemma-4-E2B-it-IQ2_XXS.gguf`), same
machine, greedy decoding:

| | squeezeflow (NPU + CPU) | llama.cpp CPU (`b9fcf77`) |
|---|---|---|
| Prompt processing (prefill) | **141–143 tok/s** | 80–93 tok/s |
| Generation, new text | **32–33 tok/s** | ~26 tok/s |
| Generation, editing code from the prompt | **39 tok/s** | ~26 tok/s |
| Generation, copying code from the prompt | **54 tok/s** (~2x) | ~26 tok/s |
| Memory (peak server PSS) | 1.8 GiB | — |

Stock FastFlowLM with its own Q4NX checkpoint peaks at 5.8 GiB. That checkpoint
uses a different quantization, so the memory numbers are not a like-for-like
comparison.

**Precision.** llama.cpp is *teacher-forced*: at every position it sees the same
prefix the NPU saw.

- The NPU's token is llama.cpp's argmax at **89–100%** of positions, depending
  on the prompt.
- Where the two disagree, llama.cpp's own margin is small.
- No NPU token ever fell outside llama.cpp's top 10.
- An optimization was kept only if this agreement stayed the same.

**Model quality.** The model is small (E2B) and quantized to 2 bits. It makes
mistakes and repeats itself, and llama.cpp does the same on the same file. This
project is about the engine, not the model.

## How it works

1. **IQ2P, a lossless transcoding.**
   - Each GGUF block (IQ2_XXS, Q2_K, Q4_K) is rewritten as bit planes that an
     AIE core decodes with a few vector instructions.
   - Every weight comes out identical, bit for bit.
   - Source: `src/flm_iq2/compact.py` and `iq2p.h`.
2. **Decode through FastFlowLM's fused layer.**
   - AMD's projection kernel in the decode layer is replaced by one that reads
     IQ2P blocks.
   - That is one NPU dispatch per layer, and all 35 layers go in a single
     runlist.
   - The head (Q5_K, 262k rows) runs on the CPU with AVX-512 BF16, exact.
3. **Hybrid NPU + CPU prompt path.**
   - The prompt goes through in chunks of 16 tokens. On the NPU, each weight
     block is decoded once and multiplied by several tokens. Per token, the
     result is bit-identical to the decode kernel's.
   - Norms, RoPE, K/V, attention with an exact softmax and the per-layer input
     path run on the CPU in fp32, alongside the NPU.
   - AMD's prefill GEMM was rejected because it rounds to bfp16 and loses
     precision.
4. **Prompt-lookup speculative decoding.**
   - When the output repeats a passage from the prompt or from itself, the
     engine drafts the continuation and verifies up to 16 tokens in one pass.
   - Accepted tokens skip the layers.
   - A gate turns speculation off when it does not pay, so new text does not
     get slower.

## Layout

| Path | Contents |
|---|---|
| `src/flm_iq2/` | IQ2P format, AIE kernels (decode and M-token prefill), engine generation |
| `src/compat/` | C++ overrides injected into FastFlowLM's Gemma 4 engine build (`p7_overrides.hpp`, `p8_overrides.hpp`) |
| `src/iq2/` | Earlier phases: IRON operators, GGML oracles, host references |
| `scripts/` | Builds (`build-pN-*.py`), NPU runs (`pN_*_run.py`), entry points (`start-*.sh`) |
| `tests/` | Host tests (no NPU needed) |
| `docs/` | Plan and results of each phase, with numbers and limits |
| `site/` | Project page (GitHub Pages) |

## Requirements and reproduction

- **Hardware:** an XDNA2 NPU (tested only on the Ryzen AI 5 330, "Krackan"),
  the `amdxdna` driver, and access to `/dev/accel/accel0`.
- **Software:** Linux, Python 3.14, GCC, CMake and Ninja.
  - `fastflow-sdk==0.1.0` is installed by `scripts/bootstrap-sdk.sh` into a
    local `.venv`.
  - Versions are pinned in `toolchain-lock.json`.
- **Weights:** downloaded from Hugging Face at the pinned commit by the
  preparation scripts (`scripts/p4_index_model.py`,
  `scripts/p4_prepare_model.py`).

A full reproduction still follows the project's phase chain:

1. the P0 baseline;
2. the P4 control (`scripts/build-p4-full.py`);
3. P7.1 (`scripts/build-p7-engine.py`);
4. P8 (`scripts/build-p8-engine.py`).

Each build checks the previous ones by hash. **There is no one-command install
yet**; that is a next step. After the builds:

```bash
bash scripts/start-p8.sh --prompt "Write a Python function that reverses a list."
bash scripts/start-p8.sh --no-spec ...         # without speculation, for comparison
.venv/bin/python -m unittest discover -s tests # host tests
```

Artifacts (builds, models, `run-*/result.json` evidence) live in `artifacts/`,
outside the repository. The docs cite those paths as local evidence.

## Documentation

- [P7: decode through the NPU's fused layer](docs/P7-results.md)
- [P8: plan (ideas evaluated, measurements)](docs/P8-PLAN.md)
- [P8: hybrid prefill and speculative decoding](docs/P8-results.md)
- [P4.2: llama.cpp reference on the same GGUF](docs/P4.2-results.md)
- [P4.3: paired RAM and speed](docs/P4.3-results.md)
- [Consolidated state (2026-12-05)](docs/STATE-2026-12-05.md)
- [Full history of phases P0–P7](docs/HISTORY.md)

## Limits

- **One model:** Gemma-4 E2B, on NPU2 only. The fused layer is specific to this
  architecture.
- **Speculation depends on the text.** It helps when the answer reuses the
  prompt and is neutral on new text.
- **The head runs on the CPU** (~8 ms per token). When speculation succeeds, it
  is ~40% of the time per token.
- **This is an experiment,** not a product. It handles text only, with no
  images or audio.

## License

MIT (see `LICENSE`). Parts derived from AMD's SDK (Apache-2.0 WITH
LLVM-exception / MIT) and from GGML (MIT) are listed in `NOTICE`. FastFlowLM's
NPU binaries (xclbin, libraries) are under AMD's own license and are **not**
part of this repository. squeezeflow is an independent project, not affiliated
with AMD or FastFlowLM.
