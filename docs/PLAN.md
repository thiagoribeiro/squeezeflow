# Plano de trabalho — v0.3

Data original: 03/12/2026; prioridade atualizada em 04/12/2026.
Base: documento do usuário em Downloads, versão 0.1.

## Objetivo

Demonstrar se IQ2/IQ3 preservados em memória comprimida permitem executar
modelos úteis para coding no Ryzen AI 5 330 com 16 GiB de RAM. Reutilizar
FastFlowLM e preservar Q4NX, attention, KV cache e API.

Prioridade reafirmada pelo usuário em 04/12: primeiro executar os modelos
quantizados dentro do FastFlowLM aproveitando a NPU e demonstrar economia
de RAM durante a inferência. Desempenho vem depois. Os 20 tokens/s são uma
meta futura de otimização, não um gate para integrar o loader/modelo.
IRON é uma ferramenta de implementação, não o objetivo da frente.

A próxima entrega é o loader compacto: inventário completo de tensores
GGUF, mapeamento dos pesos sem expansão integral, manifesto para o runtime
C++ e substituição das alocações Q4NX persistentes. Só preparar um arquivo
compacto, mapear pesos ou executar uma projeção não aprova modelo completo
nem economia de RAM na inferência.

Entrega ativa em 05/12: [modelo de texto GGUF inteiro](P4-full.md) no motor,
com todas as projeções e head. A extensão passou no teste nativo em
`bash scripts/start-p4-full.sh`: oito tokens, onze testes de matriz e oito
travessias das 35 camadas. O PSS foi 1,48 GiB, sem swap. A primeira
rota usa buffers temporários limitados por matriz, descompactação/GEMM na
NPU e o prefill existente para o decode. Esse aceite funcional não aprova
qualidade ou uso prático: o decode reportado foi 0,10 tok/s. O próximo
trabalho é GEMV para um token e validar resposta curta completa; a medição
comparativa do GGUF inteiro fica depois; etapas em [PROXIMOS-PASSOS.md](PROXIMOS-PASSOS.md). A prova anterior de embeddings permanece
registrada separadamente.

## Primeiro ciclo: P0 e P1

| Item | Trabalho | Aceitação | Situação |
| --- | --- | --- | --- |
| P0.1 | Inventariar hardware, memória, driver, firmware e runtime | Evidências locais e limitações de visibilidade registradas | Concluído; coleta no host em 03/12 |
| P0.2 | Fixar uma pilha SDK coerente e isolada | SDK instalado, dependências registradas e self-test aprovado no Krackan | Concluído; doctor e self-test HRX pass |
| P0.3 | Medir baseline Q4NX pequeno | Modelo/backend fixos, contexto 2k, prompt/seed fixos, warmup, 10+ repetições, TTFT/prefill/decode e memória | Concluído: Qwen3 0.6B, dez medições, 100,47 tok/s de decode, TTFT 410 ms, PSS amostrado 1,84 GiB, sem swap ativo |
| P0.4 | Reproduzir override oficial | Compilação e execução confirmadas na NPU, logs e saída conferidos | Concluído: dez pares Gemma E2B, saídas/logprobs iguais, hooks NPU concluídos |
| P0.5 | Mapear interfaces e memória | Loader, buffers, compile/dispatch, layout e caminhos separados de prefill/decode | Concluído com lacunas registradas em P0-results.md: converter binário e decode fundido |
| P1.1 | Fixar referência GGML e fixtures IQ2_XXS | Codebooks, sinais, escalas, limites e blocos reais conferidos | Concluído; amostra real de Qwen3 0.6B adquirida com hash e procedência |
| P1.2 | Referência host e repacker reversível | Comparação com GGML e recuperação exata dos blocos originais | Concluído; 20.709.376 pesos sintéticos + 1.024 reais, comparação bit a bit e round-trip |
| P1.3 | Operador isolado IQ2_XXS na NPU | Shape única, memória limitada, saída contra referência no dtype alvo e execução comprovada | Concluído; 12 casos passaram via HRX nos dois layouts, buffers locais fixos por tile |
| P1.4 | Parecer de viabilidade | Correção, custos, lacunas e recomendação GO/condicional/NO-GO apoiadas em evidências | GO condicional para P2; correção aprovada, throughput escalar ~9,88 Mpesos/s exige otimização; ver P1-results.md |

Gate P0: não iniciar kernel antes de provar uma pilha funcional e reproduzir
o override. Compilação sem hardware não satisfaz esse gate. Gate aprovado
para a PoC isolada: a comparação completa Gemma passou no host.

Gate P1: não declarar suporte de modelo completo ou economia na inferência
apenas porque o desquantizador isolado está correto.
Gate de correção isolada aprovado. O P2 também passou na NPU: decoder
vetorial correto, benchmark isolado e consumo local com buffers fixos.
A próxima entrega é uma [projeção no P3](P3.md), conforme o parecer
em [P2-results.md](P2-results.md).

## Decisões de implementação

- SDK 0.1.0 e seus pins são a referência inicial. Usar wheels em `.venv`;
  compilar toda a toolchain a partir de fontes somente se necessário.
- Distinguir FastFlowLM instalado (1.0.13) do incluído no SDK escolhido
  (1.0.14). Novos baselines devem registrar essa diferença.
- Usar HRX do SDK para o experimento. O erro ABI do XRT global é real,
  mas repará-lo não é pré-condição automaticamente para HRX.
- Começar por IQ2_XXS. Tratar BF16 e BFP16 como contratos diferentes.
- Reproduzir o override de Gemma 4 E2B, mas escolher separadamente o
  modelo mínimo do baseline e o modelo de integração IQ2.
- O override auditado cobre o prefill. Identificar o caminho GEMV/decode
  e seus hooks antes de prometer suporte a M=1.
- Uma saída expandida para buffer externo pode servir como prova de
  correção isolada. Medir esse custo e demonstrar consumo local dos tiles
  antes de reivindicar o objetivo de memória/desempenho.

## Ciclos seguintes

| Fase | Trabalho | Condição de entrada |
| --- | --- | --- |
| P2 | Comparar layout GGUF/SoA, vetorização, lookup, DMA e buffers | Concluído para decoder/consumidor isolados: 42 casos de correção, 16 configurações de benchmark e dez casos de streaming passaram; GO para projeção, ver P2-results.md |
| P3 | Integrar uma projeção de prefill e uma de decode | Projeções e camada IQ2 isolada passaram na NPU; correção RMS validada. A última captura coincide com CPU; original dentro do limite oficial. Comparação estrita de probabilidades do motor segue reprovada e preservada como diagnóstico. Ponte IQ2 de modelo completo pendente. |
| P4 | Loader/manifesto por tensor e um modelo pequeno completo | Smoke test do modelo de texto GGUF inteiro aprovado na NPU: oito tokens, onze testes de matriz e oito travessias das 35 camadas. PSS 1,48 GiB, sem swap, decode reportado ~0,10 tok/s. Qualidade de resposta completa, decode GEMV e comparação pareada de RAM pendentes. Ver estado consolidado de 05/12 e [próximos passos](PROXIMOS-PASSOS.md). |
| P5 | IQ2_XS/S e IQ3_S conforme inventário real; MoE posteriormente | Modelo completo estável e evidência de qualidade útil |
| P6 | Otimização, CLI, cache e preparação upstream | Depois da integração funcional e prova de memória; metas de70% do decode Q4NX e20 tokens/s são posteriores. |

## Métricas e decisão

Metas do documento, ainda não resultados: redução de pelo menos 35% nos
bytes dos tensores elegíveis frente ao Q4NX real. As metas de pelo menos
70% do decode Q4NX e 20 tokens/s ficam para a otimização posterior, sem
bloquear a primeira integração funcional. Reportar prefill separadamente. Medir padding,
buffers externos, pico de load, RSS/PSS, device/DMA e atividade de swap.

Separar erro da quantização IQ2, erro da conversão BF16/BFP16 e erro da
projeção. Usar referência arredondada ao dtype alvo e tolerâncias calibradas.

Em uma frente independente, avaliar inicialmente cinco tarefas reais de
coding nos candidatos que caibam na RAM. Expandir para vinte tarefas
fixas antes de integrar ao Herdr Board ou decidir sobre compra de RAM.

GO exige execução comprovada na NPU, correção e um caminho mensurável de
economia de memória. GO condicional exige gargalo localizado e hipótese
testável. Falha de acesso do sandbox não é NO-GO do hardware.

## P4 em execução: armazenamento compacto antes da otimização

`compact_gguf.py` indexa o arquivo inteiro sem desquantizar tensores.
`MappedGGUF` expõe views somente de leitura; `p4_compact_weights.hpp`
consome o mesmo manifesto e mantém o mapeamento vivo enquanto houver
uma view C++ de tensor. Bounds, alinhamento, tamanhos IQ2 e impressão
do diretório são conferidos. Formatos desconhecidos permanecem opacos;
estar indexado não significa ter um decoder NPU implementado.

`scripts/p4_index_model.py` inventariou os 601 tensores do Gemma E2B IQ2
fixado: 241 IQ2_XXS, 39 Q2_K, 35 Q4_K, dois Q5_K, um BF16 e 283 F32.
O hash dessa inspeção cobre metadados e diretório, não todos os pesos.
O arquivo comprimido tem 2.430.176.480 bytes. As tabelas de embeddings
Q5_K somam 1.891.631.104 bytes; precisam de consumidores que evitem
expansão integral. O nome IQ2 do arquivo não implica formato único.

`bash scripts/start-p4-model.sh` prepara o arquivo completo, com retomada
de download e SHA256 conferido contra o ponteiro LFS do commit publicado.
O teste C++ mapeia os pesos e acessa linhas comprimidas dos embeddings.
O arquivo completo e o teste C++ passaram. O hash publicado foi verificado.
Uma extensão separada substitui agora as duas tabelas Q8 residentes por
views Q5_K do GGUF, com descompactação das linhas na CPU. As projeções
continuam Q4NX na NPU. `bash scripts/start-p4-embeddings.sh` executa a
comparação no motor e mede RAM. Depois da correção dos marcadores,
as dez gerações do candidato passaram, com quatro capturas exatas contra
GGML. O pico de PSS amostrado caiu de 6,21 para 3,27 GiB, sem swap nos
processos. O decode mediano foi 28,81 tok/s. Esse resultado aprova apenas
a integração dos embeddings, preservando as projeções/head Q4NX na NPU.

A auditoria `artifacts/p4/allocation-audit.json` encontra 1.229.783.040
bytes nos BOs de projeção atuais. O construtor os aloca e zera antes do
carregamento. Para economizar RAM, a integração deve substituir esse
caminho e o load correspondente, e garantir que prefill/decode consumam
os pesos compactos sem conservar uma cópia Q4NX completa. Atenção/KV,
embedding, head, scratch e pico de load entram na medição final.

Próximas entregas: cache/layout comprimido das projeções com temporários
limitados; integração das alocações/load e
consumidores NPU para os formatos necessários; execução de um modelo
pequeno completo; comparação de RAM e qualidade. Contratos em [P4.md](P4.md).
IQ3 vem depois da primeira execução IQ2 completa. A meta de velocidade
fica na otimização posterior. O loader básico sozinho não fecha o P4.
