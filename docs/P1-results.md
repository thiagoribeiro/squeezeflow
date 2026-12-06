# P1 result — IQ2_XXS on Krackan

Decision: **conditional GO for P2 optimization**. The isolated decoder works on
the NPU with exact output in the cases checked. The scalar version still needs
optimizing; this data does not demonstrate speed or RAM savings for a whole
LLM.

## Evidence checked

- `artifacts/p1/npu-20261204T014247.587193Z/result.json`: `pass`, HRX runtime,
  `hardware_dispatch: true`, `real_fixture_tested: true`. All 12 cases passed:
  six data sets, two layouts each. Comparison was exact on uint16 holding BF16
  bits, with ten timed calls per case and time reported by the NPU.
- `artifacts/p1/host-reference.json`: 20,709,376 synthetic and 1,024 real
  weights approved. GGML's original C function, with a host FP16 adapter,
  matches the NumPy reference and the same C++ core compiled on the host. The
  inverse repacking recovers the original bytes.
- `artifacts/p1/real-fixture/provenance.json`: four IQ2_XXS blocks of the
  tensor `blk.0.attn_k.weight`, shape 1024 × 1024, Qwen3-0.6B. Hugging Face
  commit `92eb3efb58dec03a7e67bdc8720a1539b2594eb9`, absolute offset
  163,969,536. 5,505,024 bytes (5.25 MiB) were transferred as ranges of a
  280,496,640-byte file. There was no full download.
- SHA-256 of the 264 extracted IQ2 bytes, recomputed in this check:
  `3b4900f1095587fa66fa3db494dc5fff71bffd08d24b4a9dfbeba0622994c2de`.
  The check covers the sample; it does not verify the hash of the full GGUF.

## Observed cost

Median times from one sequential run on the host. Each case has ten
measurements; layouts were not alternated and there were no multiple benchmark
sessions. The SDK's calibrated time uses submit-to-completion measured on the
host, minus the median of an empty dispatch. It is not an on-chip cycle
counter reading.

| Case | Weights | GGML66 | SoA74 | Rate GGML / SoA |
| --- | ---: | ---: | ---: | ---: |
| Real tile | 1,024 | 128.28 µs | 126.63 µs | 7.98 / 8.09 Mweights/s |
| Synthetic streaming | 65,536 | 6.768 ms | 6.767 ms | 9.684 / 9.685 Mweights/s |
| Coverage indices × signs × sub-scales | 4,194,304 | 424.739 ms | 424.439 ms | 9.875 / 9.882 Mweights/s |

Mweights/s was computed as `blocks × 256 / latency_in_µs`. The harness's
generic `Throughput` field must not be read as a token rate or as a
projection's FLOPS. The latency includes the isolated operator's
execution/transfers; it does not separate lookup, arithmetic and DMA costs.

In the largest case, SoA reduced the median by 0.071%, using 12.12% more
compressed bytes (74 instead of 66 per block). The difference does not justify
choosing SoA as the default with this data. Keep GGML66 as the compact
reference and SoA as an experimental candidate. The real sample has only one
tile, so it does not give a representative throughput measure for real
weights.

The kernel uses one core and four blocks per tile. The depth-two FIFOs have
4,624/4,688 bytes of payload, independent of the total number of blocks. The
LUTs and reservations are listed in P1.md and in the compiler artifacts. The
test materializes the whole BF16 output in an external buffer: the largest case
writes 8 MiB expanded. That is fine for the isolated proof, but the memory goal
requires consuming and reusing tiles locally.

## Condition to proceed

The IQ2_XXS → BF16 path was proven on hardware for the tested cases. The
hypothesis to test now is reducing the scalar cost per weight, with vector
operations and a lookup suited to AIE2P. DMA controls must be measured and the
layout comparison repeated on the same load before attributing a gain to any
component.

P2 must preserve the exact results and demonstrate locally consumed output with
a fixed-size buffer. After that, a projection can be integrated, including
FastFlowLM's BFP16 contract. The IQ2 loader API, fused decode, total memory,
quality and tokens/s goals remain open. The current scalar result does not
approve the goals of 35% savings or 70% of Q4NX decode.
