# P7 — Resultados

Medido em 2026-12-06 neste notebook (Ryzen AI 5 330, NPU XDNA2), com o
GGUF `Gemma-4-E2B-it-IQ2_XXS.gguf` (SHA do publisher conferido pelo runner),
`temperature=0`, contexto de 2048 e o mesmo coletor do P4 (`p0_baseline`).

## Velocidade e memória

| Rota | Decode (tok/s) | Prefill (tok/s) | PSS pico | Evidência |
|---|---|---|---|---|
| llama.cpp CPU (`b9fcf77`, 6 threads) | 25,6–26,4 | 75–93 (prompts de 6–10 tokens) | — | `artifacts/p4/reference/run-20261206T005248.544357Z/llama-server.log` |
| P6 (prompt NPU, decode CPU) | 15,3–15,5 | 26–28 | — | `docs/P6-results.md` |
| FLM stock (Q4NX, outro checkpoint) | ~27,7 | — | 5,77 GiB | P0/P4.3 |
| **P7 v1** (blocos de 5120 B) | **30,0** | 36,5 | 2,05 GiB | `artifacts/p7/engine/run-20261206T021744.588868Z` |
| **P7.1** (blocos compactos) | **32,5** | **43,1** | **1,74 GiB** | `artifacts/p7/engine-compact/run-20261206T023619.729984Z` |

Notas da tabela:

- O P7.1 roda 128 tokens com o prompt "Explain in detail how a CPU cache
  works." O P7 v1 usa o prompt do P4, com 17 tokens de resposta.
- **Tempo por token no P7.1** (mediana):
  - 22,9 ms nas 35 camadas, numa runlist;
  - 8,0 ms na head Q5_K na CPU;
  - 0,04 ms no embedding.
- **Pesos das camadas em RAM** (blobs IQ2P): 1,23 GB no v1 e 0,89 GB no
  P7.1. Fora os embeddings Q5_K, que continuam no mmap do GGUF.
- **PSS do P7.1:** 1.123 MB de Shmem (BOs da NPU), 373 MB anônimos e 329 MB
  de arquivo (as páginas do GGUF).

## Tempo de uma camada na NPU (µs, `run_iters`, contexto 100, pesos reais)

| Tipo (camadas) | Stock Q4NX | P7 v1 | P7.1 |
|---|---|---|---|
| swa com down Q2_K (0–3) | 549 | 796 | 502 |
| swa (5–8, 10–13) | 546 | — | 497 |
| global (4, 9, 14) | 614 | 626 | 563 |
| swa_skip (15–33, sem 19/24/29/34) | 798 | 759 | 660 |
| global_skip (19, 24, 29, 34) | 847 | 811 | 701 |

O que os tempos mostram:

- **A camada não é limitada pelo cálculo.** Sem o cálculo IQ2, a swa_skip
  mede 662 µs contra 660 com o cálculo.
- Pela regressão, cada camada tem **~300–400 µs fixos** (atenção, normas,
  estágios do design) e lê os pesos a ~110 GB/s marginais.
- **O ganho do P7.1 vem de mover menos bytes:**
  - cerca de −30% em o, up, gate e down;
  - Q2_K de 4 para 2 bits por código;
  - q em um objeto, e só k|v em dois.

## Precisão contra o llama.cpp (mesmo GGUF)

Comparação teacher-forced (`scripts/p42_reference.py`): o llama.cpp CPU vê o
mesmo prefixo que a NPU em cada posição.
Evidência: `artifacts/p4/reference/run-20261206T084146.803095Z/result.json`.

| Rota | Posições | Mesmo argmax | Diferença de logprob (mediana / p95) | Token da NPU fora do top-10 do llama.cpp |
|---|---|---|---|---|
| P4.1 (GEMV fp32, sem a camada fundida) | 95 | 96,8% | 0,036 / 0,28 | 0 |
| P7.1, requisição 0 | 128 | 98,4% | 0,039 / 0,25 | 0 |
| P7.1, requisição 1 | 128 | 96,1% | 0,025 / 0,35 | 0 |

- As divergências de argmax acontecem onde o próprio llama.cpp tem margem
  pequena entre os dois primeiros tokens (0,12–0,58 nat).
- O P7.1 concorda com o llama.cpp tanto quanto o P4.1 concordava: a camada
  fundida não perdeu precisão mensurável frente à rota anterior.

## Limites

- **Arredondamento:** a acumulação fp32 da NPU não reproduz bit a bit o
  modelo numpy em ~3% das somas. Veja "Verificação" em `docs/P7.md`.
  Algumas saídas da camada diferem em 1–2 ulps, e mais em valores perto de
  zero.
- **Determinismo:** o warmup e a amostra divergem porque o coletor muda o
  prompt de sistema de propósito (`Trial 0000` / `Trial 0001`). Repetindo o
  mesmo pedido (`start-p7.sh --repeat-first`), saem tokens e logprobs
  idênticos: `artifacts/p7/engine-compact/run-20261206T055215.621269Z`
  (`repeat_identical_to_trial_1: true`, 34,4 tok/s com 64 tokens).
- **RAM:** os blocos IQ2P usam ~3,4 bits/peso (planos de bits), não os
  2,06 do GGUF. O FIFO da camada exige blocos de tamanho uniforme, e
  pli_gate/pli_up continuam em blocos de 16 KiB.
- **Prefill:** passa um token por vez pela camada de decode. Fica acima do
  P6, mas abaixo do llama.cpp (GEMM em lote).
- **Head na CPU:** 6,3 ms no microbenchmark e 8 ms dentro do servidor. O
  piso de leitura dos 277 MB da tabela é 4,5 ms (61 GB/s).
- **Qualidade:** as respostas longas repetem, como no P4.2. Isso é qualidade
  do IQ2_XXS e acontece também no llama.cpp.

## Próximos passos possíveis

1. Compactar os blocos de pli_gate/pli_up (16 KiB → 3,5 KiB por bloco), o
   que tira ~43 MB/token (≈0,9 ms).
2. Prefill em lote (M>1) na camada fundida: os pesos lidos uma vez servem
   vários tokens.
3. Head: ~1,5 ms de diferença entre o benchmark e o servidor (threads,
   frequência).
