# P8 — Plano: passar da paridade para vantagem clara da NPU

Ponto de partida (P7.1, `docs/P7-results.md`): 32,5 tok/s de decode e 43 tok/s
de prefill. O llama.cpp CPU faz ~26 e 80–93 tok/s.

Tempo de um token no P7.1:

| Parte | Tempo | Onde roda |
|---|---|---|
| Custo fixo das 35 camadas (atenção, normas, estágios) | ~12 ms | NPU |
| Leitura dos pesos das camadas (0,89 GB) | ~11 ms | NPU |
| Head (tabela Q5_K de 277 MB) | ~8 ms | CPU, com a NPU parada |

Todo número de ganho abaixo é **estimativa**, que só vale depois de medida. A
saída precisa continuar idêntica: tokens e logprobs iguais aos do P7.1 com o
mesmo prompt, ou divergências registradas e explicadas.

## Avaliação das ideias

### 1. Formato mais enxuto em memória, mais fácil de processar (ideia do usuário)

- **No decode, vale.** A camada é limitada pela leitura de memória: sem o
  cálculo IQ2, a swa_skip mede 662 µs contra 660 com ele. Sobra cálculo
  ocioso na NPU, então um formato mais denso e mais caro de decodificar pode
  sair mais rápido.
- **Onde estão os bytes a mais:**
  - O IQ2P usa ~3,4 bits/peso: três planos de bits por peso, para a NPU
    decodificar com `select`.
  - O IQ2_XXS original usa 2,06 bits: um índice de 8 bits da grade para cada
    8 pesos, mais os sinais.
  - Os pesos das camadas cairiam de 0,89 GB para ~0,5–0,6 GB, o tamanho do
    GGUF (0,49 GB).
- **Risco:** o AIE2P não tem *gather* vetorial. Consultar a grade de 256
  entradas para 32 linhas ao mesmo tempo pode tornar o kernel limitado por
  cálculo. O primeiro passo é medir isso em um bloco isolado.
- **Formatos intermediários a testar:**
  - **(a)** índice de grade de 8 bits + sinais, expandido no core por
    tabela;
  - **(b)** grade reduzida em 2 planos + correção;
  - **(c)** Q2_K/Q4_K já ficam perto do tamanho original.
- **"Cálculos de matriz" (unidades `mmul` do AIE):** só ajudam com várias
  linhas de ativação ao mesmo tempo (prefill, verificação especulativa). Com
  um token por vez a operação é uma GEMV e a unidade de matriz não acelera.
  Por isso essa parte da ideia entra no item 4.
- **Estimativa:** −4 a −5 ms por token (~32 → ~38 tok/s), se o cálculo
  continuar escondido.

### 2. CPU e NPU ao mesmo tempo (ideia do usuário)

- **O limite é a dependência.** Dentro de um token tudo é sequencial:
  camadas → head → próximo token → camadas. A head precisa da saída da última
  camada, e o próximo token precisa do argmax da head. Por isso não dá para
  simplesmente rodar a head do token N junto com as camadas do token N+1.
- **Onde a sobreposição funciona:**
  - **(a) Dividir a head entre CPU e NPU**, só se as duas juntas lerem a
    memória mais rápido que a CPU sozinha. Elas dividem a mesma RAM DDR5 e o
    pico teórico não é muito maior que os 61 GB/s que a CPU já atinge.
    Precisa de medição (P8.0).
  - **(b) Decodificação especulativa**, a forma de aproveitar CPU e NPU em
    paralelo de verdade:
    - a CPU propõe k tokens prováveis, por exemplo repetindo trechos do
      próprio texto ou do prompt (*prompt lookup*);
    - a NPU confere os k de uma vez;
    - como a camada é limitada pela memória, conferir 4 tokens deve custar
      pouco mais que conferir 1, porque os pesos são lidos uma vez só;
    - com temperatura 0 a saída é **a mesma** da geração normal, desde que a
      camada com k tokens dê os mesmos bits que a camada com 1;
    - as respostas do IQ2_XXS repetem muito, o que favorece a proposta por
      repetição.
  - **(c) iGPU (Radeon do Krackan):** é pequena e divide a mesma RAM. Fica
    como opção para a head, com prioridade baixa.
- **Estimativa para (b):** 1,3–2x em texto repetitivo e ~1x em texto novo.
  Depende do item 4 (camada com M>1).

### 3. Head mais rápida (minha)

- A head roda em 8 ms no servidor e em 6,3 ms no microbenchmark; o piso de
  leitura é 4,5 ms.
- O que fazer:
  - fixar threads e afinidade;
  - evitar a passada extra do softcap;
  - verificar a diferença entre o servidor e o benchmark.
- **Estimativa:** −2 a −3 ms (~32 → ~36 tok/s). É barato e tem risco baixo.

### 4. Camada fundida com M>1 tokens (minha; base de 2b e do prefill)

- Os pesos lidos uma vez servem k tokens. As unidades de matriz entram aqui,
  como sugere a ideia 1.
- O que serve:
  - **Prefill em lote:** hoje vai um token por vez, a 43 tok/s. Em lote pode
    passar bem dos 80–93 do llama.cpp. A estimativa só existe depois de medir
    o custo da camada com M=4/8/16.
  - **Verificação especulativa** (2b).
- **Custo:** é a maior mudança. A atenção precisa ser causal dentro do lote,
  o KV recebe k posições e as sequências mudam. Exige a mesma aritmética da
  camada com M=1, para que tokens e logprobs não mudem.

### 5. Energia (minha)

- A vantagem mais provável da NPU é gastar menos watts por token, mesmo com
  velocidade parecida.
- O sensor `amdgpu power1_input` (potência do SoC) é lido sem root.
- Medir J/token do P7.1 contra o llama.cpp com o mesmo prompt.

## Ordem proposta (com portões)

| Etapa | O quê | Portão para seguir |
|---|---|---|
| **P8.0** Medições (curtas) | Energia por token, P7.1 contra llama.cpp. Banda de memória com CPU e NPU lendo juntas (decide 2a). Custo da camada stock com M>1, se o design do IRON tiver variante; senão, uma estimativa pelo perfil. | Números em `artifacts/p8/` |
| **P8.1** Head | Threads, afinidade, softcap; comparar o tempo no servidor e no benchmark. Head dividida CPU+NPU só se o P8.0 mostrar banda somada maior. | Tokens e logprobs iguais; −2 ms medidos |
| **P8.2** Formato denso (protótipo) | Kernel de bloco IQ2_XXS de ~2,1–2,5 bits; teste de bloco contra `pack.accumulate`; tempo isolado. Se ganhar: camada inteira, depois motor. | Bloco correto; camada mais rápida que o P7.1 |
| **P8.3** Camada M>1 | Variante do `DecodeLayer` para k tokens: atenção causal no lote, KV de k posições. Verificar contra a camada M=1 posição a posição. | Bits iguais aos de M=1; custo(k)/custo(1) medido |
| **P8.4** Prefill em lote | O motor usa a camada M=k no prompt. | TTFT e prefill tok/s contra o llama.cpp |
| **P8.5** Decode especulativo | Proposta por repetição na CPU, verificação M=k na NPU, head para k posições numa leitura só. | Saída idêntica ao P7.1; tok/s medido em textos repetitivos e novos |

- **Por que essa ordem:**
  - P8.0 e P8.1 são baratos e decidem se a ideia 2a vale.
  - P8.2 ataca o decode direto e é independente do resto.
  - P8.3 é a base cara de P8.4 e P8.5. Sai depois porque o custo dele só é
    conhecido depois das medições do P8.0.
- **Teto realista sem especulação:** com P8.1 e P8.2, ~40–45 tok/s
  (~1,6x o llama.cpp).
- **Para passar de 2x:** é preciso o P8.5, ou cortar os ~12 ms fixos da
  camada, o que significa reescrever o design da AMD. Isso fica fora deste
  plano.

## Resultados do P8.0 (2026-12-06)

Script: `scripts/p8_measure.py energy|concurrency` (+ `scripts/p8_bw.cc`).

### Energia por token (decode, mesmo GGUF, prompt e sistema, greedy, 192 tokens)

Evidência: `artifacts/p8/energy/run-20261206T123039.690687Z/result.json`.

| | P7.1 (NPU + head na CPU) | llama.cpp CPU (6 threads) |
|---|---|---|
| Decode (medido no cliente) | 30,6 tok/s | 23,1 tok/s |
| Potência média do SoC (PPT) | 23,8 W | 34,9 W |
| **Energia por token** | **0,78 J** | 1,51 J |
| Acima do ocioso (~10,3 W) | 0,44 J | 1,07 J |

- A NPU gasta **1,9x menos energia por token**, ou 2,4x menos contando só o
  que fica acima do ocioso.
- O PPT é a potência do pacote informada pelo SMU, sem a DRAM. Os dois
  braços rodaram em sequência, com 20 s de pausa (SoC a 44 °C no início e
  55 °C no fim).
- O decode medido no cliente é menor que o do servidor (32,5 no P7.1),
  porque inclui o streaming. O llama.cpp ficou abaixo dos 25,6–26,4 do P4.2:
  esta geração é mais longa (192 tokens).
- No braço da NPU, os 23,8 W incluem a head na CPU (8 threads, ~25% do
  tempo) e a CPU esperando a NPU.

### CPU e NPU lendo memória ao mesmo tempo

Evidência: `artifacts/p8/concurrency/run-20261206T123519.818573Z/result.json`.

| | Valor |
|---|---|
| CPU sozinha, 4 / 8 threads | 59,1 / 54,4 GB/s |
| Camadas na NPU sozinhas | 22,95 ms/token |
| Camadas na NPU com a CPU lendo em 4 threads | **28,47 ms/token (+24%)** |
| CPU durante esse decode | ~34 GB/s (as passadas também disputam com a head) |

- **A RAM é um teto comum de ~60–65 GB/s.** Com a CPU lendo ao mesmo tempo,
  a NPU fica mais lenta na mesma proporção, e a soma das duas mal passa a CPU
  sozinha.
- **A ideia 2a fica descartada:** dividir a head entre CPU e NPU não ganha
  banda.
- **A head na NPU também fica descartada, por precisão.** O `LMHead` do
  IRON/FastFlowLM estreita os produtos e os logits para bf16 (erro de até
  1,4% do maior logit) e usa um `tanh` aproximado (erro de até ~1,1 no logit
  com softcap 30, segundo o README do operador). A head continua na CPU,
  exata em fp32.

### O que isso muda

O limite físico do decode é **bytes lidos por token ÷ ~60–65 GB/s**:

| Formato dos pesos | Bytes/token (camadas + head) | Piso de tempo | Teto de tok/s |
|---|---|---|---|
| IQ2P atual (3,4 bits) | 0,89 + 0,28 = 1,17 GB | ~18–19,5 ms | ~51–55 |
| Densidade do GGUF (~2,1 bits) | 0,49 + 0,28 = 0,77 GB | ~12–13 ms | ~77–83 |

- **O formato denso (P8.2) é a maior alavanca do decode,** porque sobe o
  teto físico em ~50%.
- A especulação (P8.5) multiplica por cima disso: os mesmos bytes servem k
  tokens.
- **O llama.cpp não é limitado pela memória:** lê os mesmos 0,77 GB a ~20
  GB/s. A CPU dele está limitada pelo cálculo, e é aí que a NPU leva
  vantagem.
- **Custo da camada com M>1:** o IRON só tem a camada de decode com M=1; o
  prefill do FastFlowLM usa outros operadores (`gemm`, `prefill_attn`). Só
  dá para medir esse custo construindo a variante (P8.3).
- **Ordem revista:** P8.1 (head, barato) → P8.2 (formato denso) → P8.3–P8.5.

## Resultados do P8.1 e do teste decisivo do P8.2 (2026-12-06)

### Head na CPU (P8.1)

Microbenchmark: `token_embd` Q5_K × bf16 em AVX-512 BF16, 262.144 linhas.

- **4 e 8 threads dão o mesmo tempo** (6,9 / 6,8 ms). O SMT não ajuda: o
  gargalo são as portas vetoriais dos 4 núcleos, não a memória (o piso de
  leitura é 4,5 ms).
- **Pausa de 23 ms antes da head, simulando o servidor:** o tempo não muda;
  frequência e acordar as threads não explicam nada.
- **O `tanh` do softcap custa ~0,3 ms**, sem `-ffast-math`.
- **Duas linhas por iteração** (cadeias de acumulação independentes): 8,5
  ms, pior.
- **Escalas vetorizadas:** −0,15 ms, dentro do ruído, e mudariam o
  arredondamento do termo de offset.
- **O que sobra:** a diferença entre o servidor (7,9 ms) e o benchmark
  (6,8 ms com a máquina quente) parece térmica ou de orçamento de potência
  do SoC, com a NPU ativa logo antes. Não há ganho barato aqui. Fica como
  está.

### Quanto cálculo sobra na NPU (decide o P8.2)

Tempo da camada (`run_iters`, contexto 100), repetindo o trabalho do kernel
IQ2 n vezes por bloco (só cronometragem):

| Kernel IQ2 | swa_skip (15) | global_skip (19) |
|---|---|---|
| sem cálculo (P7.1) | 662 µs | — |
| 1x (P7.1) | 660 µs | 701 µs |
| 2x | 1.125 µs | 1.218 µs |
| 3x | 1.688 µs | 1.756 µs |

- Cada passada extra custa ~470–560 µs.
- **Com 1x, o cálculo (~520 µs + base) e a leitura (~660 µs) estão
  praticamente empatados.**
- **Consequência:**
  - reduzir só os bytes não acelera, porque o cálculo vira o limite;
  - reduzir só o cálculo também não, porque a memória continua limitando.
- **O formato denso com tabela de consulta (P8.2) fica descartado como
  planejado.** O `aie::parallel_lookup` do AIE2P gasta ~8–10 instruções por
  consulta de 32 pistas (conversão, `load_lut` ×2, shuffles), contra os 2
  `select` de hoje. A camada ficaria mais lenta.
- **O que corta os dois ao mesmo tempo:** usar cada peso decodificado em
  vários tokens. A decodificação e a leitura são divididas por k e só os MACs
  crescem. É a camada com M>1 (P8.3).

### Estimativa da especulação (sem NPU)

Simulação de *prompt lookup* sobre 34 saídas greedy já gravadas (P7.1 e P4.1,
≥ 64 tokens), usando só o texto gerado, não o prompt:

| Rascunho de até K tokens | Tokens por verificação (mediana, mín–máx) |
|---|---|
| K=2 | 1,60 (1,28–2,35) |
| K=4 | 1,78 (1,33–3,20) |
| K=8 | 1,94 (1,36–4,30) |

- O ganho final é esses tokens ÷ (custo da camada com M=K+1 ÷ custo com
  M=1).
- **A head também precisa rodar K+1 vezes.** Ela é limitada pelo cálculo na
  CPU, mas a decodificação da linha pode ser dividida entre os k vetores
  (estimativa: ~2x o tempo para 4 tokens).
- As saídas medidas vêm quase todas dos mesmos 3 prompts e repetem muito.
  Em texto novo, espere menos.

### Ordem revista

1. **Prefill em lote pelo caminho de prefill do próprio FastFlowLM:** GEMM
   com desquantização no IRON (`iron.operators.flm.gemm` + `prefill_attn`),
   trocando a desquantização Q4NX pela IQ2P como no P7. É o maior ganho
   certo (TTFT) e reaproveita o design da AMD.
2. **Camada de decode com M>1 + especulação:** ganho esperado de ~1,2–1,6x
   em texto repetitivo. O `design.py` da camada tem ~1.600 linhas e todos os
   estágios (rms, rope, KV, atenção, glu, pli) precisam aceitar M tokens. É
   o maior risco do plano.
3. **Ajuste fino do kernel IQ2 junto com escalas compactas** (a em 4 bits, D
   em fp16: −8% de bytes): só rende se cálculo e bytes caírem juntos. Ganho
   esperado ≤ 10%.

## Precisão do prefill da AMD e custo de M tokens (2026-12-06)

- **O GEMM de prefill do FastFlowLM/IRON (`ProjectionGEMM`) perde precisão
  no AIE2P.**
  - `precision='medium'`, a do exemplo da AMD e do P4: arredonda A e B para
    bfp16ebs8, com 8 valores dividindo um expoente.
  - `'high'`: MACs bf16, com as somas parciais arredondadas para bf16 a cada
    K tile.
  - `'highest'`: recusado pelo operador.
  - Usar esse caminho no prompt mudaria o KV cache e as respostas. **Fica
    descartado.** O prefill em lote passa a usar o mesmo kernel exato do
    decode, com M tokens.
- **Custo de M tokens por leitura de peso, dentro da camada real**
  (`run_iters`, contexto 100; kernel IQ2 que decodifica cada coluna uma vez
  e acumula M tokens; só cronometragem):

| Camada | M=1 | M=4 | Razão |
|---|---|---|---|
| swa_skip (15) | 651 µs | 801 µs | 1,23 |
| global_skip (19) | 704 µs | 949 µs | 1,35 |

- **M=8 com laços totalmente desenrolados** estoura a memória de programa
  do core (≈1 KB a mais). Precisa de um laço não desenrolado em m.
- **Só as projeções foram multiplicadas;** rms, rope, atenção e pli
  continuam com 1 token. A camada M>1 completa vai custar mais que isso.
  Mesmo assim, **4 tokens por ~1,3–1,6x o custo de 1** dão prefill
  estimado de ~110–130 tok/s e especulação de ~1,1–1,4x.

## Status

- Prefill híbrido exato: feito, 134–137 tok/s, sem perda de precisão. Ver [P8-results.md](P8-results.md).
- Especulação por prompt lookup (verificação pelo caminho híbrido): feita.
  - Cópia: 53,8 tok/s contra 32,5.
  - Edição: 39,3 contra 32,0.
  - Texto novo: neutra.
  - Precisão contra o llama.cpp igual à execução sem especulação.
  - Ver [P8-results.md](P8-results.md#decode-especulativo-por-prompt-lookup-p85).
- Próximo: baratear a verificação (camada M>1 fundida na NPU) e a head.

## Regras

- O P7.1 (`artifacts/p7/engine-compact`) e o controle do P4 não são
  sobrescritos. O P8 escreve em `artifacts/p8/`.
- Nenhuma tolerância é afrouxada. A comparação com o llama.cpp
  (`scripts/p42_reference.py`) roda em toda mudança que afete a aritmética.
- Benchmarks longos só no fim de cada etapa, por causa do calor.
