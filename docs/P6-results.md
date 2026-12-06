# P6 — Otimização do decode GGUF: NPU + CPU (em andamento)

Data: 2026-12-05. Ponto de partida: P4.1, com 3,59 tok/s e GEMV de ~244 ms
por token.

## Diagnóstico

Variantes de diagnóstico de `GGUFGEMV32`, só para medir tempo
(`diag` em `src/iq2/gguf_gemv.py`): pular o decode, pular o MAC, ou os
dois, mantendo o mesmo tráfego DMA.

| Shape | Completo | Sem decode | Sem MAC | Sem ambos |
|---|---|---|---|---|
| IQ2_XXS 1536→12288 | 1.992 µs | 402 µs | 1.863 µs | 296 µs |
| Q2_K 6144→1536 | 4.047 µs | 332 µs | 3.955 µs | 289 µs |
| IQ2_XXS 1536→256 | 256 µs | 181 µs | 246 µs | 180 µs |

- ~80 % do tempo do kernel é a descompactação no core.
- O MAC é barato, e DMA mais despacho custam ~0,18–0,3 ms por chamada.
- A soma de tempo isolado × chamadas por shape (~240 ms) bate com o GEMV
  medido no motor. Trocas de contexto deixaram de ser o gargalo depois do
  P4.1.

Decomposição do decoder IQ2 (1536→12288):

| Parte | Custo |
|---|---|
| Consultas escalares às tabelas de máscara e sinal | ~1.090 µs |
| Escalas + metadados | ~520 µs |
| Seleções vetoriais + gravação | ~230 µs |

## Mudanças

1. **`src/iq2/gguf_fast.cc` (`iq2_decode_fast`).**
   - As escalas dos 8 grupos saem como um vetor:
     `(2·sub+1)·c` com c ∈ {8, 25, 43}, multiplicado por |d|/8. O produto
     FP32 é exato (≤22 bits significativos), seguido de um único RNE para
     BF16.
   - Os sinais são calculados com paridade SWAR, porque
     `ksigns_iq2xs[i] == i | paridade(i)<<7` (conferido contra a tabela
     fixada), em vez de quatro consultas à tabela.
   - Índices e metadados são lidos em 16 bits.
2. **Loops desenrolados**: `-fno-unroll-loops` saiu do build do GEMV.
3. **Os 4 `ffn_down` Q2_K vão para a rota CPU**, junto com K/V e head. No
   AIE eles custavam ~4 ms cada.

## Verificação

- `scripts/p41_kquant_exhaustive.py --fast-iq2`: **todos os 7.074.816
  blocos** dos 241 tensores IQ2_XXS, bit a bit iguais ao oráculo GGML.
  - Primeira versão: `kquant-20261205T220044.094109Z`.
  - Versão final, desenrolada: `kquant-20261205T220345.872840Z`.
- Self-tests one-hot do motor: 11 casos, sendo 4 pela rota CPU
  (`CPU_BASIS_CASE_PASS`).

## Mudanças, segunda rodada

4. **Lookups em dois passos.** Primeiro todas as consultas às tabelas dos 8
   grupos, que são independentes; depois as seleções vetoriais. O
   escalonador consegue sobrepor as latências.
5. **Decode + MAC fundidos** (`gguf_gemv_iq2_fused` em `src/iq2/gguf_gemv.cc`,
   `GGUFGEMV32(fused=1)`).
   - Cada par de grupos decodificados (64 pesos) vai direto para o
     acumulador; os pesos BF16 não passam pela memória.
   - Mantém a ordem de acumulação: 64 lanes, `mul` no primeiro bloco de 64,
     `mac` nos demais, estado FP32 entre blocos K e o mesmo `fold` final.
6. **Tabela de máscaras de 32 bits** (`IQ2_MASKS32`, derivada sem perda da
   grade fixada em `gguf_gemv.py`): mask8 na metade baixa, mask25 na alta.
   As quatro consultas por grupo se combinam em pares.
7. **gate+up numa GEMV.**
   - Os pares `ffn_gate`/`ffn_up` IQ2_XXS de cada camada são empacotados
     como uma matriz de 2N linhas (`pairs` no `gemv.json`, shapes `(K, 2N)`
     extras, mesma imagem).
   - A chamada do gate calcula as duas metades. A do up é guardada e
     entregue na chamada seguinte, depois de conferir com `memcmp` que a
     entrada é a mesma.
   - O prefill lê os blocos originais por um alias.
   - Resultado: 242 → 207 dispatches por token.

## Verificação, segunda rodada

- Decoder: todos os 7.074.816 blocos IQ2_XXS bit a bit iguais ao GGML
  (`kquant-20261205T222217.088794Z`).
- Kernel fundido contra decode e MAC separados: 9 tensores (os 7 shapes
  IQ2_XXS), 3 ativações aleatórias em escalas 0,1/1/10, **zero bits
  diferentes** (`artifacts/p4/gemv-decode/fused-vs-separate.json`).
- Self-tests do motor (11 casos) e a mesma resposta do controle.

## Resultado

| | P4.1 | Rodada 1 | Rodada 2 |
|---|---|---|---|
| IQ2_XXS 1536→12288, isolado | 1.992 µs | 1.510 µs | 1.101 µs |
| Dispatches GEMV por token | 246 | 242 | 207 |
| GEMV por token (motor) | ~244 ms | ~165 ms | ~117 ms |
| Token total | ~290 ms | ~220 ms | ~170 ms |
| Decode (smoke de 17 tokens) | 3,59 tok/s | 4,86 tok/s | **6,08 tok/s** |
| PSS pico | 1,63 GiB | 1,63 GiB | 1,60 GiB |

Runs: `run-20261205T220457.582595Z` (rodada 1) e
`run-20261205T222422.768817Z` (rodada 2), em
`artifacts/p4/gemv-decode/engine/`. Mesma saída do controle nas duas.

## Terceira rodada: prompt pela GEMV (TTFT)

8. **GEMV de prompt** (`GGUFGEMV32M`, `gguf_gemv_m` em `src/iq2/gguf_gemv.cc`,
   M=16).
   - Cada tile de pesos é decodificado uma vez e multiplicado por 16 linhas
     de ativação.
   - Para cada par (linha de peso, linha de ativação), a acumulação é a
     mesma da GEMV de um token: o prompt dá **os mesmos bits** que
     processar token por token.
   - Usa duas imagens (IQ2_XXS e BF16). O motor registra só as imagens de
     formatos que vão para a NPU: são 4 imagens GEMV, dentro do limite de 16
     xclbins.
   - K/V e Q2_K seguem linha a linha na CPU.
   - Para voltar à rota antiga (decode em lotes + GEMM M=512):
     `FLM_P6_PROMPT_GEMV=0`.
9. **Verificação.** GEMV de prompt contra GEMV de um token linha a linha:
   7 tensores (IQ2_XXS e BF16), M=8 e M=16, **zero bits diferentes**
   (`artifacts/p4/gemv-decode/prompt-gemv-M8.json`, `prompt-gemv-M16.json`).
   Custo de 16 linhas numa matriz 1536→12288: 2,45 ms, contra 1,11 ms de
   uma linha.

| | Antes | Depois |
|---|---|---|
| Prefill de 46 tokens | 4,93 s (9,3 tok/s) | **1,75 s (26 tok/s)** |
| Prefill de 83 tokens | — | 3,2–3,3 s (25 tok/s) |
| Decode (smoke de 17 tokens) | 6,08 tok/s | 6,1–6,3 tok/s |

Runs: `run-20261205T223019.940947Z` (smoke),
`run-20261205T223234.071713Z` e `run-20261205T223354.750580Z` (96 e 128
tokens).

**Referência (P4.2) depois da mudança.** Com o llama.cpp
(`artifacts/p4/reference/run-20261205T223531.571706Z`):
- concordância de argmax sob teacher forcing de 95,8–97,7 %;
- token da NPU sempre no top-10 da referência;
- divergências com margem de 0,08–0,59, quase empates.

São os mesmos níveis de antes da mudança do prefill.

Observação: nos runs longos, a segunda requisição decodifica mais devagar
(4,4–4,6 contra 5,5–5,6 tok/s). É coerente com o throttling térmico visto
no P4.3.

## Quarta rodada: lookup vetorial da grade

10. **`aie::parallel_lookup` no decoder IQ2** (`IQ2_VLUT=1`, padrão, em
    `src/iq2/gguf_fast.cc`).
    - Os 64 bytes de índices e metadados do bloco entram num vetor.
    - Os 32 índices viram chaves `2·idx` e `2·idx+1`. Quatro fetches de 16
      devolvem os 256 bytes da grade fixada, já na ordem dos pesos. A tabela
      é `IQ2_GRID_LUT_AB/_CD` (`iq2_grid_lut()` em `gguf_gemv.py`), no layout
      medido pela sonda.
    - As máscaras 8/25/43 de cada grupo saem de comparações vetoriais
      (`aie::eq`), sem extração escalar.
    - Escalas e sinais continuam escalares. Uma versão vetorial das escalas
      (int32 de 32 lanes) deu os mesmos bits, mas ficou mais lenta: 1.191 µs
      contra 966 µs. Foi descartada.
    - `data_size` dos cores GEMV: de 4.096 para 12.288 bytes (as tabelas
      ocupam 8 KiB).
    - A GEMV de prompt (M=16) não tem espaço para as tabelas. Ela compila com
      `IQ2_VLUT=0` (lookups escalares), que é outro código com os mesmos
      bits.
11. **Verificação.**
    - Todos os 7.074.816 blocos IQ2_XXS iguais ao GGML
      (`kquant-20261205T230115.867716Z`).
    - Kernel fundido contra decode separado: 9/9 tensores com zero bits
      diferentes (`fused-vs-separate.json`).
    - GEMV de prompt (escalar) contra GEMV de um token (vetorial): 7
      tensores, zero bits diferentes (`prompt-gemv-M16.json`).
    - Self-tests do motor: 11 casos, e a mesma resposta do controle.

| | Rodada 3 | Rodada 4 |
|---|---|---|
| IQ2_XXS 1536→12288, isolado | 1.101 µs | 966 µs |
| GEMV por token (motor) | ~116 ms | ~106–120 ms |
| Decode (smoke de 17 tokens) | 6,1–6,3 tok/s | **6,44–6,50 tok/s** |
| Prefill de 46 tokens | 1,75 s | 1,77–1,81 s |

Run: `run-20261205T230316.930334Z` (PSS pico 1.699.176 KiB).

Divisão atual de um token (~165 ms): GEMV na NPU ~106 ms (207 chamadas,
das quais ~37 ms são custo fixo de despacho), head Q5_K na CPU ~22 ms, K/V e
`ffn_down` Q2_K na CPU ~25 ms, atenção ~6 ms.

A head lê 277 MB por token (262.144 × 1.056 B), então é limitada pela banda
de memória.

## Quinta rodada: híbrido CPU + NPU

Ideia do usuário: pôr a CPU para trabalhar junto com a NPU. Medições neste
laptop (Ryzen AI 5 330: 4 núcleos Zen 5 com AVX-512, XDNA2):

- **Na NPU, cada GEMV de decode (um token) tem custo fixo de despacho.** Com
  25 % das linhas na NPU, as 207 chamadas por token ainda gastam ~63 ms.
  No prompt, com 16 tokens por chamada, a NPU ganha com folga.
- **A CPU faz a GEMV IQ2_XXS inteira do modelo (467 MB) em ~39 ms** com
  AVX-512 (benchmark isolado). A banda de leitura medida é de 55–59 GB/s,
  então o kernel é limitado pela computação escalar (índices, sinais,
  escalas), não pela memória.

Divisão adotada: **a NPU faz o prompt e a CPU faz o decode.**

12. **Dot IQ2_XXS, Q2_K, Q4_K e Q5_K com AVX-512**
    (`src/compat/p6_kquant_avx512.hpp`, grade fixada em
    `src/compat/p6_iq2_grid.hpp`).
    - Mesma fórmula por grupo da rota CPU anterior, com somas FP32
      vetoriais.
    - O build já usava `-ffast-math`, que permite reordenar as somas.
    - A head Q5_K caiu de ~21 para ~11 ms.
13. **Divisão de linhas** (`FLM_P6_NPU_FRAC`; padrão 0, ou seja, decode na
    CPU).
    - A NPU calcula o prefixo `[0, n_npu)`; a CPU, o resto, numa thread
      persistente. Há shapes NPU parciais para frações de 1/8 a 3/4.
    - O BO da GEMV continua com todas as linhas (`FLM_P6_BO_FULL=1`): o
      prompt usa a NPU inteira, e o decode da CPU lê o próprio BO. A RAM é a
      mesma de antes.
    - Com `FLM_P6_BO_FULL=0`, o BO só guarda as linhas da NPU, e a CPU lê as
      outras direto do mmap do GGUF.
14. **`OMP_WAIT_POLICY=passive`** (definido em `scripts/p41_run.py` e no
    braço gguf do `p43_paired.py`).
    - Com espera ativa, as equipes OpenMP do decode, de K/V e da head
      giravam disputando as 8 threads de hardware.
    - Só essa mudança levou a rota CPU de 7 para 12 tok/s.
    - Testes com `GOMP_SPINCOUNT` foram piores.
15. **K/V em paralelo com Q** (`FLM_P6_OVERLAP`): uma thread calcula K/V na
    CPU enquanto a NPU calcula Q. Só vale quando Q está na NPU. Com o decode
    na CPU, ficou desligado, porque só disputaria os mesmos núcleos.
16. **Sem zerar o padding** (padrão; `FLM_P41_ZERO_PAD=1` volta a zerar).
    - Antes, cada GEMV de decode zerava e sincronizava as 256 linhas
      padding do buffer de saída: ~6 MB por chamada no `ffn_gate`.
    - Essas linhas nunca são lidas: os logprobs (token, logprob e top-5)
      ficaram **bit a bit idênticos** nas 254 posições do prompt de 128
      tokens (`run-20261205T235622.973082Z` contra
      `run-20261205T235733.515201Z`).

**Verificação.**
- Self-test one-hot do motor (11 casos): passa pela rota CPU em todas as
  linhas, incluindo a divisão de linhas, e bate em bits com as fixtures.
- Referência llama.cpp (`artifacts/p4/reference/run-20261206T001032.616353Z`):
  - concordância de argmax de 94,5–96,8 %;
  - token sempre no top-10 da referência;
  - os mesmos níveis da rota NPU.

| | Rodada 4 (NPU) | Rodada 5 (prompt NPU, decode CPU) |
|---|---|---|
| Token de decode | ~165 ms | **~75 ms** |
| ↳ GEMV IQ2 | ~106 ms (NPU) | ~47 ms (CPU) |
| ↳ head Q5_K | ~22 ms | ~11 ms |
| Decode, smoke de 17 tokens | 6,44–6,50 tok/s | **14,2–14,4 tok/s** |
| Decode, 96 e 128 tokens | 4,4–5,6 tok/s | 12,4–13,1 tok/s |
| Prefill de 46 tokens | 1,77 s | 1,61–1,69 s |
| PSS pico | 1,70 GB | 1,71 GB |

Runs: `run-20261206T000537.119679Z` (smoke),
`run-20261206T000831.329552Z` e `run-20261206T000928.340000Z` (96 e 128
tokens).

Varredura da fração da NPU no decode (mesmo build, `passive`):

| `FLM_P6_NPU_FRAC` | Token | Decode |
|---|---|---|
| 1,0 | 141 ms | 7,6 tok/s |
| 0,25 | 107 ms | 10,1 tok/s |
| 0,125 | 97 ms | 11,1 tok/s |
| 0 | 90 ms | 12,0 tok/s |

Esses tempos são de antes de tirar o zeramento do padding, que baixou o
token de 90 para 75 ms.

**Tentativas descartadas.**
- **Ativação Q8_K + VNNI** (como o llama.cpp): ~25 % mais rápido no
  benchmark, mas o self-test one-hot diverge em 1 ulp. A escala
  `d = 1/(-127/max)` não reconstrói 1,0 exatamente. Não afrouxei o teste.
- Grade em tabela float: mesmos bits, mesmo tempo.
- Dot BF16 (`vdpbf16ps`): bits diferentes, mesmo tempo.
- Sinais e escalas vetorizados por bloco: mesmos bits, 64 contra 39 ms.
- CPU lendo do BO com espera ativa: lento por causa da disputa de threads,
  não do BO; com `passive`, ler do BO custa o mesmo que ler do mmap.

**Limites.**
- O decode já não usa a NPU para as matrizes. Ela ainda faz o prompt, as
  operações do motor do SDK (normas e elementwise) e
  `per_layer_model_proj` (BF16).
- Rodar todas as matrizes do decode na NPU continua possível com
  `FLM_P6_NPU_FRAC=1`.
- A velocidade varia com o estado térmico do laptop (±15 % entre runs
  seguidos).

## Sexta rodada: prefill híbrido e decode sem NPU

17. **GEMV de prompt na CPU** (`kqavx::dot_rm<2,8>`): 2 linhas de peso × 8
    linhas de ativação por passo. Cada grupo de pesos é decodificado uma vez
    e aplicado às ativações.
    - Para cada par (peso, ativação), as operações são as mesmas do dot de
      uma linha: **mesmos bits** (benchmark: 0 diferenças).
    - Benchmark com 16 tokens: 225 ms para todos os tensores IQ2, contra
      ~435 ms da NPU.
18. **Prompt dividido** (`FLM_P6_PROMPT_NPU_FRAC`, padrão 0,375): a NPU
    calcula as primeiras linhas e a CPU o resto, ao mesmo tempo.

    | Fração na NPU | Prefill de 46 tokens |
    |---|---|
    | 1,0 | 1,64–1,67 s |
    | 0,375 | 1,26–1,31 s |
    | 0,25 | 1,36 s |
    | 0 | 1,35–1,37 s |

    A NPU ganha pouco aqui por causa do custo fixo de cada uma das 726
    chamadas.
19. **Atributo de alvo nos dots AVX-512** (`KQ_TARGET`, com F16C).
    - O motor é compilado sem `-mf16c`, e por isso o GCC não fazia inline de
      `half_to_float` (`target("f16c")`).
    - Cada chamada fora de linha despejava os acumuladores. A GEMV de prompt
      na CPU caiu de 1.857 para 1.107 ms.
20. **`per_layer_model_proj` (BF16) na CPU no decode** (`kqavx::dot_bf16`).
    Era a última matriz do decode na NPU (2,8 ms por token).

**Verificação.**
- Self-tests one-hot do motor: passam, incluindo a matriz BF16 pela CPU.
- Referência llama.cpp (`artifacts/p4/reference/run-20261206T005248.544357Z`):
  - concordância de argmax de 94,9–96,8 %;
  - token sempre no top-10;
  - mesmo nível das rodadas anteriores.

| | Rodada 5 | Rodada 6 |
|---|---|---|
| Decode, smoke de 17 tokens | 14,2–14,4 tok/s | **15,3–15,5 tok/s** |
| Decode, 96 e 128 tokens | 12,4–13,1 tok/s | 13,2–14,2 tok/s |
| Prefill de 44–46 tokens | 1,61–1,69 s | **1,32–1,35 s** |
| Prefill de 83 tokens | 3,03–3,07 s | 2,27–2,33 s |
| PSS pico | 1,71 GB | 1,71 GB |

Runs: `run-20261206T004958.764135Z` (smoke),
`run-20261206T005055.019098Z` e `run-20261206T005150.512996Z` (96 e 128
tokens).

Token de decode (~70 ms):

| Parte | Tempo |
|---|---|
| GEMV IQ2 na CPU | ~45 ms (o benchmark isolado dá 39) |
| Head Q5_K | ~11 ms |
| Atenção | ~5 ms |
| Operações do motor | ~9 ms |

## Próximos passos

- **Ativação Q8_K com uma referência exata própria.** Seria o dot do GGML
  (`ggml_vec_dot_iq2_xxs_q8_K`) no lugar da fixture one-hot BF16.
  - Daria ~25 % na GEMV da CPU e a aritmética do llama.cpp.
  - É uma mudança de contrato e precisa ser decidida e registrada.
- **Decode na NPU com menos despachos:** um kernel por camada inteira.
- **Head Q5_K:** ~11 ms, contra ~5 ms se fosse limitada pela banda.
