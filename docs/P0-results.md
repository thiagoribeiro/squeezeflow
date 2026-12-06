# P0 — Result and decision

Status: **GO for the isolated IQ2 PoC (P1)**.

Main evidence:
`artifacts/p0/gemma-compare-20261204T003054.138783Z/comparison.json`.
The report records `integration_evidence=pass` and
`numerical_assessment=within_observed_stock_repeat`.

## Gemma E2B comparison

Ten pairs, same weights, same payloads, effective context 2048, 83 input
tokens and 128 generated. The libraries were checked in the processes' memory
maps. IRON dequantization and Q projection returned state completed (4) while
the model ran on the NPU.

In all ten pairs, text, reasoning, tokens and top-5 candidate sets matched.
The maximum difference of the chosen and top-5 logprobs was zero; the original
repeat control also gave zero. 1,280 output tokens were compared per arm, plus
warmups/control. This does not verify every logit, prompt, shape or
architecture.

| Median | Original | IRON |
| --- | --- | --- |
| Client TTFT | 731.32 ms | 658.35 ms |
| Prefill | 114.44 tok/s | 127.27 tok/s |
| Decode | 27.30 tok/s | 27.45 tok/s |
| Sampled peak PSS | 6.2185 GiB | 6.2220 GiB |

On this load, prefill +11.22% and TTFT −9.98%; decode practically equal.
These are sequential measurements of one short prompt, not a general guarantee
of gain. The override covers prefill; decode keeps the original overlays.
Memory use is essentially equal: IQ2 is not implemented yet.

No swap was observed on the monitored server pages, nor global swap-in. There
were 1,559 and 2,710 pages of global swap-out (6.09 and 10.59 MiB in 4 KiB
pages), respectively. These counters may include other applications; they do
not mean a total absence of swap activity.

## Source map additions

Paths below are relative to the SDK's Gemma sources unless stated otherwise.

| File:symbol | Confirmed contract |
| --- | --- |
| `src/include/tensor_utils/q4_npu_eXpress.hpp::Q4NX` | Inherits SafeTensors, declares convert_model, reorder and dequant. Implemented in libq4_npu_eXpress.so; the audited checkout ships the header and binaries, not the converter implementation. No GGUF/IQ2 loader was found here. |
| `src/detail/gemma4e_npu/gemma4e_npu_def.hpp::gemma4e_desc::load_layer_weights` | Reads tensors through descriptors and reorders them to offsets in the quantized BO. Up/gate are interleaved in slices; type, size and alignment are part of the contract. |
| `src/detail/gemma4e_npu/gemma4e_npu.cpp::Impl::load_weights` | Loads embeddings, norm, per-layer projections and head, syncing BOs. The layer_weights_loaded and head_weights_loaded hooks exist but are not replaced in this experiment. |
| `gemma4e_npu.cpp::Impl::set_context_length` | Generates decode sequences and the runlist for global/swa and skip variants, using per-layer proj_weights. |
| `gemma4e_npu.cpp::Impl::forward` | Runs the fused-layer runlist, waits for completion and runs the LM head. Does not use the prefill example's ProjectionGEMM. |
| `gemma4e_npu.cpp::Impl::_prefill_with_mm` | Prepares geometry and buffers and calls the prefill blocks; path validated by the dequant/GEMM hooks. |
| IRON `iron/common/declare/operator.py::Operator.design_key` | Build identity includes the declaration and the names of bound values. Not equivalent to the future weight manifest. |
| iron-tools `aie/utils/compile/__init__.py::NPU_CACHE_HOME` | Compiled cache isolated in artifacts/npu-cache. The experimental weight/layout cache does not exist yet. |

## Decision and limits

The environment, baseline and integration gate passed to P1. Versions were
pinned, hardware and operator tests were run, the override was reproduced in
the model, and the memory contracts and gaps were identified.

P1 does not need to change the binary converter: the proof starts with IQ2
blocks and an isolated operator. Integrating GGUF files in P3/P4 will require
explicitly loading compact buffers and handling the fused decode. The current
operator swap still writes an expanded intermediate to external memory. Neither
IQ2 support nor IQ2 savings are proven.

The next work is in [P1.md](P1.md): host reference, fixtures, reversible
repacking and then a first IQ2_XXS dequantizer on the NPU.
