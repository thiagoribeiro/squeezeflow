# FastFlowLM Turbo — IQ2/IQ3 na NPU XDNA2

Experimento para manter pesos GGUF comprimidos na RAM e desquantizar blocos
na NPU, reutilizando a engine FastFlowLM. O primeiro alvo é IQ2_XXS.

O P0 passou: ambiente, operadores e integração Gemma E2B foram executados
na NPU Krackan. Nos dez pares original/IRON, texto, tokens e logprobs foram
iguais. Nesta carga, prefill foi de 114,44 para 127,27 tok/s e TTFT de 731
para 658 ms; decode ficou próximo de 27,4 tok/s e PSS de 6,22 GiB.
Esses resultados P0 são Q4NX/BFP16, sem IQ2. O decoder host e o
repacker IQ2_XXS passaram contra a função original GGML em 20,7 milhões de
pesos sintéticos e um tile de GGUF real. Os 12 casos do operador IRON
passaram na NPU2 via HRX, nos dois layouts, com igualdade dos bits BF16.
A versão escalar chegou a 9,88 milhões de pesos/s no maior caso do P1.
O P2 também passou: decoder vetorial e consumo local de tiles na NPU,
com os limites registrados no relatório. A primeira projeção isolada do
P3 também passou na NPU, incluindo decoder, packing local e multiplicação
fundidos em 1/4/8 cores, sem matriz de pesos expandida em DDR. O P3.4
agora passou: uma projeção Q de prefill IQ2 na engine real, onze chamadas
iguais ao controle em bits e dez gerações de 32 tokens concluídas. Decode
O P4 agora executou o modelo de texto GGUF inteiro na NPU em um teste
curto. Qualidade e velocidade prática continuam pendentes, abaixo.

- [Plano de trabalho](PLAN.md)
- [Estado consolidado e descobertas em 05/12/2026](ESTADO-ATUAL-2026-12-05.md)
- [Próximos passos detalhados](PROXIMOS-PASSOS.md)
- [Resultados do P4.1 (GEMV GGUF, 3,6 tok/s)](P4.1-results.md)
- [P4.2: referência llama.cpp no mesmo GGUF](P4.2-results.md)
- [P4.3: RAM e velocidade pareadas (PSS −71 %)](P4.3-results.md)
- [P4.4: servidor sem pesos Q4NX](P4.4-results.md)
- [P6: otimização do decode (4,9 tok/s, em andamento)](P6-results.md)
- [P7: decode pela camada fundida da NPU (32,5 tok/s, acima do llama.cpp CPU)](P7-results.md)
- [Auditoria inicial e bloqueios](P0.md)
- [Resultado e decisão do P0](P0-results.md)
- [Primeira etapa IQ2_XXS](P1.md)
- [Resultado e decisão do P1](P1-results.md)
- [Trabalho de otimização P2](P2.md)
- [Resultado e decisão do P2](P2-results.md)
- [Projeção IQ2 no P3](P3.md)
- [Resultado parcial do P3](P3-results.md)
- [Projeção de um token e integração de decode](P3-decode.md)
- [Q IQ2 na camada fundida de decode](P3-layer.md)
- [Ligação do array de decode ao motor](P35-engine.md)
- [Versões selecionadas](../toolchain-lock.json)

## Prioridade atual: modelo comprimido na RAM e inferência na NPU

```bash
bash scripts/start-p4-full.sh
```

O objetivo reafirmado pelo usuário é executar modelos IQ2/IQ3 dentro do
FastFlowLM, preservando os pesos comprimidos e demonstrando economia de
RAM durante a inferência. Desempenho será otimizado depois; 20 tokens/s
é uma meta futura, sem bloquear a primeira integração funcional.

A extensão para o modelo de texto GGUF inteiro passou: onze testes de
matriz, oito travessias das 35 camadas e oito tokens gerados. O comando
acima repete esse smoke test. Usou 1,48 GiB de PSS, sem swap, e reportou
apenas 0,10 tok/s. A saída ainda é curta demais para validar qualidade.
Essa primeira rota usa um workspace por matriz e reaproveita o prefill
para o decode. Próximo trabalho: GEMV para geração de um token e uma
resposta completa. Contrato e limites em [P4-full.md](P4-full.md).

A inspeção do Gemma IQ2 encontrou 601 tensores: 241 IQ2_XXS, 39 Q2_K,
35 Q4_K, dois Q5_K, um BF16 e 283 F32. O arquivo tem 2,43 GB, sendo
1,89 GB nas duas tabelas de embeddings Q5_K. O loader mantém essa mistura
comprimida e expõe linhas dos embeddings sem expandir a tabela inteira.
Reconhecer o armazenamento ainda não implementa os consumidores NPU de
todos esses formatos. Detalhes em [P4.md](P4.md).

O checkpoint completo já foi baixado e seu SHA256 conferido contra o autor.
A extensão `artifacts/p4/engine-embeddings/bundle/` compilou: troca as duas
tabelas Q8 residentes por linhas Q5_K lidas diretamente do GGUF. A leitura
de embeddings continua na CPU, como no motor anterior; as projeções e a
head continuam no caminho Q4NX/NPU nesta etapa intermediária.

O teste anterior (`bash scripts/start-p4-embeddings.sh`) executou dez gerações
com o motor anterior e dez com a extensão de embeddings, conferindo as
capturas em prefill/decode contra GGML e RSS/PSS/swap. A descompactação de 24
linhas reais já passou no host, com igualdade em FP32 e BF16. A execução
`run-20261205T145058.741164Z` passou: dez gerações de 32 tokens, conclusões
NPU confirmadas e quatro capturas dos embeddings exatas contra GGML.
O pico de PSS amostrado caiu de 6,21 para 3,27 GiB (47,37%), sem swap
nos processos. O decode mediano foi de 28,30 para 28,81 tok/s; essa pequena
diferença não estabelece ganho de velocidade. O baseline completo foi
reutilizado com hashes verificados. Decisão: `artifacts/p4/engine-embeddings/decision.json`.

Essa extensão de embeddings ainda não substitui as projeções Q4NX pelos pesos IQ2/Q2_K/
Q4_K do GGUF. Textos podem mudar por usar embeddings de outra quantização;
a comparação de qualidade do modelo completo continua pendente.

Para repetir somente o inventário por intervalos HTTP, use
`.venv/bin/python scripts/p4_index_model.py`; com arquivo local,
adicione `--gguf /caminho/modelo.gguf`.
Para preparar novamente o checkpoint completo, use
`bash scripts/start-p4-model.sh`.

A auditoria identificou 1.229.783.040 bytes nos buffers de projeção antigos.
A nova extensão completa substitui essas alocações e conecta o decoder
GGUF ao GEMM NPU; o primeiro teste nativo passou.
A redução de RAM do processo já foi demonstrada neste recorte de embeddings;
a primeira inferência do GGUF inteiro também passou, com qualidade e
velocidade prática ainda pendentes. Plano em [PLAN.md](PLAN.md).

O diagnóstico numérico anterior foi preservado: o motor corrigido gera
os mesmos 320 tokens, mas reprova a igualdade estrita das probabilidades.
Na última camada capturada, nossa saída é exata contra CPU e o original
fica dentro do limite oficial. Detalhes em [P35-engine.md](P35-engine.md).

## Evidência de RAM e desempenho

| Escopo | Evidência medida | Alcance |
| --- | --- | --- |
| Motor P0 com pesos Q4NX | Prefill 114,44 → 127,27 tok/s; TTFT 731,32 → 658,35 ms | Ganho com operadores IRON, sem IQ2 |
| Projeções IQ2 isoladas | Descompactação e multiplicação locais, sem matriz W expandida em DDR | Mecanismo para reduzir memória validado; não mede RAM total de um modelo |
| Projeção Q IQ2 de um token | Melhor variante 1,088 ms; controle BF16 expandido 0,192 ms | IQ2 ainda cerca de 5,7 vezes mais lento nesse teste; controle usa mais bytes de pesos |
| Embeddings Q5_K no motor com projeções Q4NX/NPU | PSS 6,21 → 3,27 GiB (47,37% menor), sem swap; decode 28,30 → 28,81 tok/s | Dez gerações por braço; integração parcial, qualidade do modelo completo pendente |
| GGUF IQ2 completo, texto | Smoke test de oito tokens; PSS 1,48 GiB, sem swap; decode reportado 0,10 tok/s | Execução completa comprovada; resposta útil e velocidade prática pendentes, sem comparação pareada de RAM |

O adaptador atual ainda usa quadros e buffers grandes para compatibilidade.
O P4 removeu as cópias residentes dos embeddings; os buffers de projeção
ainda precisam ser substituídos. Fontes: [P0-results.md](P0-results.md),
[P3-decode.md](P3-decode.md) e [P4.md](P4.md).

## Camada fundida com Q em IQ2 aprovada

```bash
bash scripts/start-p3-layer.sh
```

O teste executa uma camada SWA inteira: Q usa o IQ2 Gemma real e os
outros pesos são sintéticos Q4NX/BF16. Confere normalização, atenção,
MLP e cache K/V, incluindo os limites da janela. As 20 checagens passaram
na NPU, incluindo passthrough Q4NX, Q real/zero e restauração nos contextos
37/511/512/700. Consolidação: `artifacts/p3/layer/layer-decision.json`.
Mantém os quadros de transferência antigos como ponte de
correção, sem conclusão de economia de RAM. Continua separado do servidor.
Contrato e aceitação em [P3-layer.md](P3-layer.md).

## Projeção de um token: correção aprovada, tempo 15,4% menor

```bash
bash scripts/start-p3-decode-fast.sh
```

A projeção IQ2 M=1 passou na NPU: oito probes sintéticos e nove com os
pesos Gemma, todos iguais em bits ao controle SDK. No Gemma, a mediana
foi 1,292 ms contra 0,192 ms do controle com pesos BF16 já expandidos.
É correção aprovada, ainda sem vantagem de tempo. Consolidação:
`artifacts/p3/decode/gemv-decision.json`.

O perfil também passou: Gemma completo 1,287 ms, descompactação sem MAC
1,179 ms, MAC sem descompactação 0,209 ms e transferências 0,109 ms.
Isso aponta para o decoder como primeiro alvo; esses tempos não são
parcelas aditivas. Evidência: `artifacts/p3/decode/profile-decision.json`.

As duas variantes passaram na NPU com resultados iguais em bits. Na
mesma sessão Gemma, baseline 1,286 ms, `unrolled66` 1,088 ms e `aligned68`
1,075 ms. Foi selecionado `unrolled66`: tempo 15,4% menor, mesmos bytes
compactos e memória local. O alinhamento adiciona 3,03% ao cache por
mais 1,23% de redução de tempo nessa sessão. Evidências:
`artifacts/p3/decode/fast-decision.json`. Os 100 testes host passaram.

O comando acima repete a comparação. Continua isolado: o decode do
modelo permanece Q4NX. A projeção selecionada ainda é mais lenta que o
controle BF16 expandido; não há ganho global de RAM ou tokens/s demonstrado.
O próximo marco é integrar Q IQ2 à camada fundida, preservando K/V e
norm/RoPE. Contrato e limites em [P3-decode.md](P3-decode.md).

## Aprovado: uma projeção IQ2 dentro do FastFlowLM

```bash
bash scripts/start-p3-prefill.sh
```

O comando extrai somente o tensor Q da camada 0 do Gemma E2B em IQ2_XXS,
prepara seu pacote e executa a extensão no servidor FastFlowLM. O GGUF é
fixado por commit e lido por HTTP ranges: não baixa o GGUF inteiro.
A origem é [Gemma-4-E2B-it-GGUF](https://huggingface.co/san27079/Gemma-4-E2B-it-GGUF/tree/b4cb0ba1e9f3a66a853879b7c94e4b41b74ed99a).

A extensão e os operadores M256/K1536/N2048 compilaram; os 87 testes host
passaram. Após corrigir o packing do controle, o run
`artifacts/p3/prefill/run-20261204T155755.459139Z/result.json` passou com
`single_prefill_projection_integration_pass` e despacho na NPU confirmado.
Warmup e dez requisições compararam 524.288 elementos por chamada, sem
diferenças em bits contra o GEMM oficial com os mesmos pesos IQ2.
A saída nativa foi consumida pelo restante do modelo, que gerou 32 tokens
por requisição. A captura também passou no bound numérico original do SDK.
Consolidação: `artifacts/p3/prefill/prefill-decision.json`.

É um teste híbrido de correção: somente essa projeção do prefill usa IQ2.
O restante e o decode continuam Q4NX; os buffers antigos ainda existem.
O modo comparativo faz cálculo extra e não mede ganho de RAM/velocidade
de um modelo completo. Usa o Gemma já adquirido no P0 e um servidor
temporário próprio. Evidências: `artifacts/p3/prefill/run-*/result.json`.
O próximo marco é P3.5: validar a projeção IQ2 M=1 e sua ligação ao caminho
que gera os tokens, cuja execução usa um runlist diferente do prefill.

## Cache de entrada: correto, sem ganho de velocidade

```bash
bash scripts/start-p3-cached.sh
```

Compara a versão aprovada de 1,650 ms com uma que guarda A na memória
intermediária da NPU e reutiliza essa cópia. No tensor real, a leitura
programada de A da RAM cai de 8 MiB para 512 KiB por chamada. O novo
caminho acrescenta um cache de 512 KiB na NPU e mantém os 60.704 bytes
locais por core. O cache é recarregado em toda chamada; os pesos IQ2
continuam sem cópia expandida externa.

Os 80 testes host e a execução na NPU passaram, incluindo a troca de
entrada e pesos. Na mesma sessão, porém, o tensor real levou 1,663 ms
com cache contra 1,639 ms sem ele; no sintético, 0,224 contra 0,207 ms.
Não houve vantagem de latência nas shapes testadas, e o cache acrescenta
memória intermediária. A versão agrupada abaixo continua selecionada.
Relatórios: `artifacts/p3/cached-npu-*/result.json` e
`artifacts/p3/cached-decision.json`. A integração de uma projeção de
prefill foi aprovada no P3.4 acima.

## Repetir o experimento de transferências agrupadas

```bash
bash scripts/start-p3-batched.sh
```

Compara a versão aprovada de 1,994 ms com uma sequência que envia todas
as rodadas em um único fluxo. No caso real, os grupos sincronizados caem
de 16 para 1 e as tarefas de transferência de 272 para 17. A quantidade
de dados e os 60.704 bytes locais por core permanecem iguais. A imagem
de cálculo compilada é idêntica byte a byte; mudam os comandos de DMA.

Os 75 testes host e o teste nativo passaram: quatro projeções completas
iguais ao SDK, quatro controles diagnósticos, one-hot, zeros, troca dos
pesos e repetição. Na mesma sessão, o tensor real caiu de 2,050 para
1,650 ms, redução de 19,54% no tempo, sem aumentar a memória local.
São 30 chamadas por configuração; ainda é uma projeção isolada. O controle
SDK com BFP preparado levou 0,209 ms e não inclui o preparo IQ2.

Relatórios: `artifacts/p3/batched-npu-*/result.json` e
`artifacts/p3/batched-decision.json`. O teste posterior de cache acima
preservou a correção, mas não melhorou a latência. A escolha continua
sendo este fluxo agrupado. Integração na engine continua pendente.

## Repetir o experimento de reutilização dos pesos

```bash
bash scripts/start-p3-tiled.sh
```

Compara blocos de 64, 128 e 256 linhas em oito cores. No tensor real,
o bloco maior descompacta cada peso uma vez, em vez de quatro, e reduz
os grupos de transferências de 64 para 16. O custo é mais memória local:
23.840, 36.128 ou 60.704 bytes por core, conforme o tamanho do bloco.

Também executa controles só de transferências, transferências com decoder
e multiplicação com pesos locais zerados. Esses controles ajudam a
investigar custos; suas saídas não representam cálculos válidos do modelo.
As variantes completas devem preservar os bits do GEMM oficial.

Os 70 testes host e a execução na NPU passaram. Na mesma sessão, o tempo
real caiu de 3,906 ms em M64 para 2,663 ms em M128 e 1,994 ms em M256:
1,96× mais rápido que o caminho M64, com os mesmos bits do controle SDK.
São medianas de 30 chamadas por configuração. O controle SDK com BFP já
preparado levou 0,213 ms; essa otimização ainda não demonstra aceleração
de um modelo completo nem elimina a diferença para esse controle.

Passaram seis projeções completas, 18 controles diagnósticos e um probe
M512 contra duas chamadas SDK M256. Relatórios:
`artifacts/p3/tiled-npu-*/result.json` e `artifacts/p3/tiled-decision.json`.
O próximo foco é o cronograma de transferências e reutilização de A;
detalhes em [P3-results.md](P3-results.md).

## Repetir a projeção fundida IQ2 (P3.3)

```bash
bash scripts/start-p3-fused.sh
```

Usa a fixture existente e compara 1, 4 e 8 cores com o GEMM oficial nas
matrizes sintética e real. O operador recebe A, IQ2 e C, com scratch local
fixo de 23.840 bytes por core, incluindo a reserva de dados. Uma permutação
inicial dos blocos IQ2 prepara o cache sem aumentar o payload; não há
reorganização BFP na CPU durante o dispatch. Os 65 testes host passaram.

O teste nativo passou: seis tiles BFP e seis configurações de projeção,
com os mesmos bits do GEMM oficial, one-hot, zeros e repetição corretos.
No tensor real, oito cores tiveram mediana de 3,873 ms para decode,
packing, MAC e DMA no mesmo dispatch. O controle SDK, já com pesos BFP
preparados, levou 0,218 ms. São 30 chamadas por configuração em uma sessão;
um e quatro cores apresentaram variação forte no caso real. Isso comprova
correção e consumo local; o desempenho ainda exige trabalho.
Relatórios: `artifacts/p3/fused-npu-*/result.json` e
`artifacts/p3/fused-decision.json`.
Detalhes de memória, tráfego e limites em [P3.md](P3.md).

## Repetir a primeira ponte IQ2

A ponte IQ2 → BF16 local → BFP16 e o GEMM oficial compilaram para NPU2.
O contrato confirmou os bytes e a orientação em uma matriz retangular
e no tensor real 1024 × 1024; 59 testes passaram. Na NPU, seis controles
de formato, quatro cargas IQ2/BFP e duas projeções M=256 foram aprovados.
No tensor real, conversão e GEMM tiveram medianas separadas de 2,973 ms e
0,213 ms, com uma cópia CPU de 0,632 ms; não são tempos de inferência.

```bash
bash scripts/start-p3.sh
```

O comando usa a fixture já adquirida no P2. Confere a conversão BFP16,
executa a projeção M=256 nas duas matrizes e compara com o controle SDK e
sua tolerância original. O relatório fica em `artifacts/p3/npu-*/result.json`.
Logs do compilador e erros ficam no mesmo diretório.

É uma ponte para validar o contrato: os tiles BF16 ficam locais, mas a
matriz BFP16 dessa projeção ocupa um buffer externo e seus blocos são
reorganizados na CPU por cópia de bytes. O caminho fundido acima remove
esse intermediário da projeção isolada. O hook na engine e o decode M=1
continuam pendentes. Detalhes em [P3.md](P3.md).

## Comparar as variantes otimizadas IQ2

O P2 tem uma variante com cálculo por grupo e outra com seleção SIMD de
32 pesos. A referência host passou em 38,01 milhões de pesos e os 42 casos
dos decoders passaram na NPU. No tensor real, o dispatch GGML66 SIMD caiu
de 112,45 para 2,96 ms frente ao escalar, numa sessão de benchmark.
Os dez casos do consumidor local também passaram: saída externa de 32
bytes e buffers locais fixos até 4.096 blocos. Isso ainda não representa
inferência de um modelo.

No terminal normal da máquina:

```bash
bash scripts/start-p2.sh
```

O comando extrai 4.096 blocos de um GGUF real (1.048.576 pesos, via ranges),
confere a referência host e compara escalar, cálculo por grupo e SIMD nos
dois layouts. São três rodadas de dez medições, com ordem alternada, mais
testes de correção e um controle de transferência/geração de zeros.
O teste adicional de streaming liga dois Workers por FIFO local e devolve
uma assinatura de 32 bytes, sem saída BF16 expandida para RAM. Esse
consumidor é diagnóstico; a projeção continua pendente.

Os relatórios ficam em `artifacts/p2/host-reference.json` e
`artifacts/p2/npu-*/result.json`, com tempos brutos, metadados do runtime,
hashes das fontes e alocação dos buffers. `--synthetic-only` usa dados
sintéticos para throughput e reaproveita o tile real do P1 para correção,
quando disponível. `--gguf /caminho/modelo.gguf` usa um arquivo local.

A correção é conferida separadamente da latência. O benchmark usa dispatch
HRX como medida principal e registra a subtração do dispatch vazio como
estimativa adicional. Se essa calibração ficar nula/negativa, preserva os
valores e marca como inconclusiva, sem calcular throughput calibrado.
Para retomar com a fixture real já adquirida e conferida no host:

```bash
.venv/bin/python scripts/p2_npu.py --real-fixture artifacts/p2/real-fixture
```

Se os decoders e benchmarks já concluíram e falta apenas o consumidor:

```bash
.venv/bin/python scripts/p2_npu.py --stream-only --real-fixture artifacts/p2/real-fixture
```

Para conferir sem NPU:

```bash
.venv/bin/python scripts/p2_reference.py --real-fixture artifacts/p1/real-fixture
.venv/bin/python scripts/p2_npu.py --compile-only --real-fixture artifacts/p1/real-fixture
```

## Executar o primeiro teste IQ2 na NPU

No terminal normal da máquina:

```bash
bash scripts/start-p1.sh
```

O comando extrai um tile IQ2_XXS de um GGUF público fixado por commit,
usando HTTP Range, com limite de 16 MiB transferidos. Recusa uma resposta
que tentasse baixar o modelo completo. Registra origem, tensor e hash do
trecho em `artifacts/p1/real-fixture/`. A referência host confere os dados
sintéticos e reais; depois o operador IRON executa os layouts original de
66 bytes e SoA de 74 bytes por bloco, comparando os bits BF16 e medindo dez
chamadas por caso com timing da NPU/HRX. Não carrega um LLM.

Se o servidor não aceitar Range, é possível usar um GGUF IQ2_XXS existente:

```bash
bash scripts/start-p1.sh --gguf /caminho/modelo.gguf
```

Para testar somente os casos sintéticos, sem rede:

```bash
bash scripts/start-p1.sh --synthetic-only
```

Os resultados ficam em `artifacts/p1/host-reference.json` e
`artifacts/p1/npu-*/result.json`. Sucesso exige comparação exata e timing
NPU; compilação sozinha recebe `compile_pass`, não aprovação de hardware.
Este é um decoder escalar de correção, com saída BF16 em buffer externo;
a integração com projeções BFP16 e decode do FastFlowLM continua pendente.

Verificação sem acesso à NPU:

```bash
.venv/bin/python scripts/p1_reference.py
.venv/bin/python scripts/p1_npu.py --compile-only
.venv/bin/python -m unittest discover -s tests -v
```

## Comparar Gemma E2B original e IRON

As duas extensões já estão compiladas com o mesmo GCC. No terminal normal
da máquina, execute:

```bash
.venv/bin/python scripts/p0_gemma_compare.py
```

O script verifica a memória disponível (estimativa do catálogo + 1 GiB de
margem), baixa o Gemma E2B uma vez e executa os braços original e IRON
sequencialmente. São dez medições em contexto 2k por braço, mais warmup;
o braço original repete a primeira requisição para medir sua variação.

Ele confere pesos e payloads idênticos, a biblioteca mapeada pelo processo,
retorno de dequantização/GEMM com estado completed e logprobs dos tokens.
O resultado fica em `artifacts/p0/gemma-compare-*/comparison.json`.
Diferenças numéricas além da repetição original recebem `review_required`,
sem declarar aprovação automática. Os logprobs são normalizados e não
substituem uma comparação de todos os logits brutos.

Para conferir somente preparação, bibliotecas e orçamento de RAM:

```bash
.venv/bin/python scripts/p0_gemma_compare.py --prepare-only
```

## Reproduzir o início do P0

Em um terminal da máquina com rede e acesso a `/dev/accel/accel0`:

```bash
bash scripts/start-p0.sh
```

O script coleta o inventário, instala `fastflow-sdk==0.1.0` em `.venv`,
registra as dependências resolvidas e executa o self-test oficial da NPU.
Não instala drivers, não altera pacotes do sistema, não encerra processos e
não baixa modelos. O teste pode falhar; isso mantém o gate de P0 pendente.

Para coletar somente o inventário, sem instalação ou execução de kernels:

```bash
python3 scripts/p0_audit.py
```

## Continuar após o self-test

O teste de operadores já passou. Para medir o baseline e depois concluir o
build da extensão, execute no terminal normal da máquina:

```bash
bash scripts/continue-p0.sh
```

Esse comando baixa/verifica `qwen3:0.6b` em `artifacts/models`, inicia um
servidor temporário em loopback, executa um warmup e dez requisições com
seed 42/temperatura zero/contexto 2048 e encerra seu próprio servidor.
Registra TTFT, prefill, decode, RSS/PSS amostrados a cada segundo e atividade
de swap. Rejeita capacidade KV diferente de 2048 e reutilização de tokens
do prompt. Seleciona o backend NPU pelo catálogo instalado (`flm` para
Qwen3), verificando o formato Q4NX antes de carregar. Depois executa o build da extensão, que pode baixar dependências
CMake/Cargo. Não encerra aplicativos existentes.

Para rodar só o baseline:

```bash
.venv/bin/python scripts/p0_baseline.py
```

Para retomar apenas o build, preservando o baseline já coletado:

```bash
bash scripts/continue-p0.sh --skip-baseline
```

O teste isolado Q4NX → BFP16 → GEMM pode ser repetido sem baixar modelos:

```bash
.venv/bin/python scripts/p0_operators.py
```

Ele confere bytes de dequantização contra `ProjectionGEMM.pack_b`, compara
a projeção com a referência usando a tolerância do operador upstream e
mede dez chamadas por operador com o mecanismo de timing do IRON.
As shapes são M=256, K=1536, N=2048, retiradas do exemplo oficial.
O intermediário está em um buffer externo; esse teste não demonstra fusão
em memória local nem suporte IQ2. O runtime é HRX explícito.

A conferência host de packing e a compilação podem ser repetidas sem NPU:

```bash
.venv/bin/python scripts/p0_operators.py --compile-only
```

Para compilar e empacotar a extensão oficial completa, sem executar o modelo:

```bash
.venv/bin/python scripts/build-p0-override.py
```

Esse build pode baixar dependências CMake e crates Rust, usando dois jobs.
Os artefatos e o cache Cargo ficam dentro do projeto. `--operators-only`
compila e faz staging apenas dos 46 operadores/sequências.
`--trace-hooks` gera o override de diagnóstico, preservando as chamadas
originais e registrando o primeiro retorno de dequantização e Q GEMM.
O diff gerado fica em `artifacts/p0/gemma4-gemm-dequant/trace-includes/`.
`--stock` usa os operadores originais e grava uma biblioteca separada em
`stock-bundle/`, compartilhando as dependências de build.
O header local `src/compat/p0_sdk_includes.hpp` é incluído antes de cada
arquivo C++ da extensão, via `FLM_OVERRIDE_FLAGS`, para corrigir o uso de
`UCHAR_MAX` sem `<climits>` no SDK 0.1.0 com GCC 16.

Os resultados ficam em `artifacts/p0/<data UTC>/`. O coletor registra
processos por nome e RSS, sem linhas de comando. No ambiente restrito do
agente, a lista de processos não representa o desktop inteiro.

## Organização

`artifacts/upstream-sources/` contém trechos completos de arquivos obtidos
pelo conector GitHub, fixados por commit e conferidos pelo hash de blob Git.
São fontes para auditoria, não checkouts completos ou dependências instaladas.
Os cabeçalhos de licença originais foram preservados. A procedência está nos
arquivos `provenance.json` e `operator-provenance.json` desse diretório.

Os checkouts completos, quando necessários, ficarão em `upstream/`, e os
modelos e caches experimentais em `artifacts/`. A instalação existente em
`/usr/bin/flm` e os modelos em `~/.config/flm` não foram modificados.
