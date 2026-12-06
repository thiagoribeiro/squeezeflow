# P8 — Resultados: prefill híbrido exato

Data: 2026-12-06. Plano e medições do P8.0: [P8-PLANO.md](P8-PLANO.md).

## O que foi feito

O prompt passava pelas 35 camadas fundidas **um token por vez** (P7.1,
~43 tok/s). Agora ele passa em **blocos de 16 tokens**:

- **NPU, as quatro projeções grandes de cada camada** (q, o, up_gate e down):
  operador `PrefillProj` (`src/flm_iq2/prefill_proj.py` + `prefill_proj.cc` +
  `iq2p_m.h`).
  - 32 cores (8 colunas × 4). Cada bloco IQ2P é decodificado uma vez e
    acumulado para 4 tokens por vez nos registradores.
  - Os pesos são lidos **dos mesmos buffers da camada de decode**: nenhuma
    cópia extra em RAM. O `x` original do FLM já mostra que um BO de um
    xclbin pode ser usado no app de outro.
  - Um único `prefill.xclbin` (o programa dos cores, `main.pdi`, é idêntico
    nos 16 shapes). Há uma sequência de instruções por (tipo de camada,
    projeção).
- **CPU, todo o resto, em fp32 com valores bf16 nos mesmos pontos do
  `reference.py` do iron**:
  - normas, RoPE;
  - K/V a partir do GGUF (Q2_K/Q4_K, dots AVX-512 do P6);
  - atenção causal com softmax exato;
  - GLU;
  - entrada por camada (`pli_down` BF16 do blob; `inp_gate`/`proj` IQ2_XXS
    do GGUF);
  - escala da camada.
- As linhas K/V do bloco são gravadas nos caches do engine, no layout da
  camada de decode. O decode continua delas sem mudança.
- `FLM_P8_PREFILL=0` volta ao caminho do P7.1 na mesma biblioteca.
  `FLM_P8_DEBUG=1` imprime estatísticas por camada.

Build: `scripts/build-p8-engine.py` → `artifacts/p8/engine/`. Reaproveita o
xclbin, as sequências e os blobs do P7.1 só para leitura.
Execução: `bash scripts/start-p8.sh [--tokens N] [--prompt TEXTO] [--token-by-token]`.

## Exatidão do kernel de M tokens

Verificação: `scripts/p8_prefill_check.py`, em blobs reais e 16 tokens
aleatórios.

- O mesmo operador compilado com `G=1` chama `iq2p::accumulate`, que é a
  chamada da camada de decode, um token por vez.
- Nos 6 casos o kernel de M tokens é **idêntico bit a bit** a ela: IQ2_XXS
  e Q2_K; q, o, up_gate e down.
- As diferenças contra o modelo numpy são exatamente as que o kernel de
  decode já tem (arredondamento do MAC fp32, documentado no P7).

Evidência: `artifacts/p8/prefill-check/run-20261206T132851.698235Z/`.

| Projeção (16 tokens) | Tempo NPU |
|---|---|
| up_gate swa_skip (24576×1536) | 1,04 ms |
| down Q2_K (1536×6144) | 0,94 ms |
| q global (4096×1536) | 0,19 ms |
| o (1536×2048) | 0,11 ms |

## Medido no engine

Prompt de 72 tokens e 48 tokens gerados, mesma biblioteca:

| | P8 híbrido | P7.1 (token a token) |
|---|---|---|
| Prefill | **134,6 tok/s** (TTFT 0,54 s) | 43,3 tok/s (TTFT 1,67 s) |
| Decode | 33,5 tok/s | 32,5 tok/s |
| 48 tokens gerados | idênticos aos do P7.1 | — |
| Logprob vs P7.1 | mediana 0,0045, máx. 0,26 | — |

Divisão do prefill (72 tokens, 527 ms):

- NPU: 381 ms em 700 chamadas;
- CPU: 138 ms, dos quais pli 78, K/V 26 e atenção 13.

A referência llama.cpp CPU faz prefill de ~80–93 tok/s.

Evidências: `artifacts/p8/engine/run-20261206T135001.258715Z` (híbrido) e
`run-20261206T135044.051425Z` (token a token). No prompt curto do P4
(46 tokens) o prefill fica em 137 tok/s
(`run-20261206T134856.024972Z`).

## Precisão contra o llama.cpp (teacher forcing, mesmo GGUF)

| Execução | Concordância de argmax | Mediana \|Δ logprob\| |
|---|---|---|
| P8 híbrido, trial 0 / 1 | 89,6% / 93,8% | 0,040 / 0,008 |
| P7.1 token a token, trial 0 / 1 | 87,5% / 95,8% | 0,048 / 0,020 |

Nenhum token da NPU ficou fora do top-10 da referência. As divergências
acontecem onde a margem da referência é pequena (0,06–1,9). O prefill
híbrido não perde precisão em relação ao caminho token a token.

Evidência: `artifacts/p4/reference/run-20261206T161141.998905Z/result.json`.

## Limites

- As etapas da CPU usam fp32 e arredondamento bf16 para o par mais próximo.
  A camada fundida usa as aproximações do AIE (rsqrt rápido, tabela de exp,
  atenção em bfp16). Por isso o KV do prompt não é igual em bits ao do
  caminho token a token; a diferença medida está nas tabelas acima.
- O tempo de NPU domina o prefill (72%):
  - são 4 chamadas por camada × 35, cada uma com sincronização;
  - o down Q2_K é limitado por cálculo (4,4 GB/s).
  - Um runlist por bloco e um kernel Q2_K mais enxuto são os próximos
    ganhos.
- O decode sem especulação não mudou: continua em ~33 tok/s. A
  especulação está na seção seguinte.

## Decode especulativo por *prompt lookup* (P8.5)

### Como funciona

O servidor continua chamando `forward(token)` um token por vez, e tudo
acontece dentro do engine (`src/compat/p8_overrides.hpp`, `p8::forward`):

1. **Proposta, na CPU.** Se os tokens já vistos (prompt e saída) terminam
   num n-grama de 5 a 8 tokens que já apareceu antes, os tokens que vieram
   depois dele viram a proposta.
2. **Verificação, numa passada só.** O token atual e a proposta passam juntos
   pelo caminho híbrido do prefill. As linhas K/V de todas as posições vão
   para o cache, e o estado final de cada posição fica guardado.
3. **Aproveitamento.** Se o servidor escolhe o token proposto, o
   `forward()` seguinte devolve o estado guardado e só roda a head, sem
   passar pelas camadas.
4. **Descarte.** Se ele escolhe outro token, as posições pendentes são
   descartadas. As linhas do cache que a proposta tinha sobrescrito voltam
   ao conteúdo anterior, e o decode segue pelas camadas fundidas.

A saída é sempre a escolha do servidor (greedy sobre os logits). A
especulação só decide quais logits já estão prontos.

### Portão e custo

- **Uma verificação custa caro.** Com até 8 tokens: ~69 ms, dos quais NPU
  49 e CPU 19. Com 16 tokens: ~111 ms. Um passo de decode custa ~23 ms de
  camadas.
- **O portão:**
  - **n-grama:** no mínimo 5 tokens; depois de uma verificação que não
    compensou (menos de 3 aceitos), só 8;
  - **espera:** cresce depois de cada verificação ruim (8, 16, 32… tokens);
  - **tamanho da proposta:** até 7 tokens, ou até 15 logo depois de uma
    verificação aceita inteira (texto sendo copiado).
- **Ajustes:**
  - variáveis `FLM_P8_SPEC_NGRAM`, `FLM_P8_SPEC_MIN_DRAFT`,
    `FLM_P8_SPEC_MAX_DRAFT` e `FLM_P8_SPEC_COOLDOWN`;
  - `FLM_P8_SPEC=0` (ou `--no-spec`) desliga a especulação.
- **Verificar até 8 tokens custa metade das 16 posições.**
  - O `PrefillProj` ganhou um parâmetro de execução (`groups`): quantos
    grupos de 4 tokens cada core calcula.
  - Os grupos agora alternam entre os dois cores de cada banda.
  - Com até 8 tokens, cada core faz 1 grupo:

| Projeção | 16 posições | Só os 8 primeiros tokens |
|---|---|---|
| up_gate | 1.039 µs | 545 µs |
| down | 950 µs | 488 µs |

  - O programa dos cores é o mesmo, e há uma sequência a mais por shape
    (`p8_*_half.bin`).
  - O resultado continua idêntico bit a bit ao kernel de decode nos 6 casos
    (`artifacts/p8/prefill-check/run-20261206T191422.983602Z`).
- **CPU sobreposta à NPU.**
  - Enquanto a NPU calcula q, a CPU calcula K/V.
  - Enquanto ela calcula o, a CPU calcula o `pli_down`.
  - O prefill subiu para **141–143 tok/s**, com logprobs idênticos aos de
    antes (diferença 0,0).

### Medido (128 tokens no máximo, 2 requisições medidas por braço, alternando com e sem especulação)

| Prompt | Com especulação | Sem especulação | Aceitos / propostos |
|---|---|---|---|
| Copiar uma função | **53,8 tok/s** | 32,5 tok/s | 165 / 201 |
| Pôr type hints numa função | **39,3 tok/s** | 32,0 tok/s | 258 / 300 |
| Texto novo ("por que o céu é azul") | 31,4 tok/s | 31,6 tok/s | 15 / 56 |

- O llama.cpp CPU faz ~26 tok/s de decode.
- Em texto que reaproveita o prompt, a NPU chega a **~2x o llama.cpp**. Em
  texto novo a especulação quase não dispara, e o resultado fica igual ao
  da execução sem ela.
- Na cópia, os tokens são idênticos com e sem especulação.
- Na edição e no texto novo, alguns tokens mudam. Os logits verificados vêm
  do caminho híbrido, que tem outra aritmética nos estágios da CPU, e isso
  troca tokens onde a margem é pequena.

**Precisão contra o llama.cpp** (teacher forcing, mesmo GGUF, 3 trials por
braço; `artifacts/p4/reference/run-20261206T194031.582038Z`):

| Prompt | Concordância de argmax, sem / com | Mediana \|Δ logprob\| sem / com |
|---|---|---|
| Cópia | 100% / 100% | 0,001–0,002 / 0,001–0,002 |
| Edição | 97,8% / 99,0% | 0,001–0,007 / 0,004–0,005 |
| Texto novo | 94,5% / 93,1% | 0,026–0,062 / 0,042–0,068 |

- Nenhum token ficou fora do top-10 da referência.
- A especulação **não perde precisão**: as diferenças ficam dentro da
  variação entre prompts.

**Evidências** em `artifacts/p8/engine/`:

| Prompt | Com especulação | Sem especulação |
|---|---|---|
| Cópia | `run-20261206T192519.686126Z` | `run-20261206T192606.907135Z` |
| Edição | `run-20261206T192656.032092Z` | `run-20261206T192755.012242Z` |
| Texto novo | `run-20261206T192848.865752Z` | `run-20261206T192938.986553Z` |

A versão final reproduz os mesmos tokens: `run-20261206T194921.076771Z` e
`run-20261206T195004.746273Z`.

**Nota sobre as comparações.** O coletor põe `Trial NNNN` no prompt de
sistema de cada requisição. Por isso cada requisição tem um prompt
diferente, e as saídas variam entre requisições de um mesmo run. Comparações
só valem para o mesmo índice de trial.

### Limites

- **O ganho depende do texto.** Ele vem de copiar ou reaproveitar trechos
  do prompt ou da própria saída. Em texto novo, a especulação fica perto
  de neutra.
- **A verificação ainda custa ~3 passos de decode.** O que pesa:
  - as 140 chamadas à NPU por bloco (~19 ms só de despacho);
  - os estágios de CPU entre elas.
  Uma camada de decode M>1 fundida, com tudo na NPU, baratearia isso. É o
  maior trabalho que falta.
- **A head (~8 ms na CPU) roda para cada token,** inclusive os aceitos. Com
  a cópia a 53 tok/s ela já é ~40% do tempo.
