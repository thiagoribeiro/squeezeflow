# FastFlowLM Turbo — estado do trabalho e descobertas

Checkpoint de 05/12/2026. Projeto: a raiz deste repositório.

## Onde paramos

> **Atualização 2026-12-06 (P7):** decode pela camada fundida da NPU com blocos GGUF sem perda, **32,5 tok/s** (llama.cpp CPU: ~26). Veja [P7.md](P7.md) e [P7-results.md](P7-results.md).

**O modelo de texto Gemma E2B, usando os pesos do GGUF IQ2_XXS, executou
dentro de uma extensão do FastFlowLM com descompactação e multiplicações
de matrizes na NPU.** O teste percorreu todas as 35 camadas e gerou oito
tokens, em duas requisições de quatro tokens cada.

O pico de memória PSS amostrado foi **1,48 GiB**, sem swap no processo.
A velocidade reportada foi apenas **0,101 token/s**. As duas saídas
contêm somente a abertura de um bloco Python e `def`: **ainda não temos
uma resposta completa que permita avaliar qualidade**.

A conclusão aceita é execução funcional curta do modelo de texto completo.
O resultado ainda não aprova uso prático, velocidade útil, qualidade de
coding, suporte geral a outras arquiteturas ou IQ3.

Evidência principal:

- [Resultado bruto do teste completo](../artifacts/p4/full-model/run-20261205T190753.621602Z/result.json).
- [Decisão consolidada do modelo completo](../artifacts/p4/full-model/decision.json).
- [Log do servidor e da NPU](../artifacts/p4/full-model/run-20261205T190753.621602Z/engine/server.log).

## Objetivo e prioridades do usuário

A ideia original é rodar modelos quantizados que economizem RAM dentro do
FastFlowLM, aproveitando a NPU do laptop. Isso deve permitir experimentar
modelos mais capazes sem depender de uma grande quantidade de memória.

A prioridade foi reafirmada pelo usuário: primeiro obter integração
funcional e preservar os pesos comprimidos; otimizar desempenho depois.
Os **20 tokens/s** citados na conversa são uma meta futura de utilidade,
não uma condição para aceitar a primeira integração funcional. IRON é a
ferramenta usada para implementar operadores, não o objetivo do projeto.

## Ambiente e modelo fixados

| Item | Referência |
| --- | --- |
| Máquina | Ryzen AI 5 330, 16 GiB de RAM |
| NPU | AMD XDNA2, Krackan/NPU2, decoder usando oito cores |
| SDK | `fastflow-sdk==0.1.0`, instalado em `.venv` |
| Runtime | HRX, com `NPU_RUNTIME=hrx` |
| Cache de compilação | `artifacts/npu-cache/` |
| Modelo | `san27079/Gemma-4-E2B-it-GGUF` |
| Arquivo | `Gemma-4-E2B-it-IQ2_XXS.gguf` |
| Commit do modelo | `b4cb0ba1e9f3a66a853879b7c94e4b41b74ed99a` |
| Tamanho do arquivo | 2.430.176.480 bytes, aproximadamente 2,43 GB decimais |
| GGML de referência | `b9fcf77a499205b15bed35b7b2f3495571bca8cf` |

O SHA256 do arquivo inteiro foi conferido contra o ponteiro LFS publicado
pelo autor no commit fixado:

```text
1573272c34cb45212d3d0ddefcf883fe4a20ffab2786d4b792bb44741c8a24f6
```

O checkpoint local está em
`artifacts/p4/complete-model/Gemma-4-E2B-it-IQ2_XXS.gguf`.
As versões e os commits da pilha estão em [toolchain-lock.json](../toolchain-lock.json).
O FastFlowLM global instalado foi distinguido da versão incluída no SDK;
usar os executáveis da `.venv` e os scripts do projeto para reproduzir.

Os testes da NPU foram executados pelo usuário no terminal do host.
O ambiente do agente permitiu editar, compilar e testar referências host,
mas não expôs `/dev/accel/accel0` para executar a inferência diretamente.

## O arquivo chamado IQ2 mistura seis formatos

O inventário encontrou **601 tensores**, sendo 317 quantizados:

| Formato | Tensores | Papel principal neste arquivo |
| --- | ---: | --- |
| IQ2_XXS | 241 | Muitas das projeções de atenção, MLP e entrada por camada |
| Q2_K | 39 | Outras projeções, incluindo K e partes de down projection |
| Q4_K | 35 | Projeções V |
| Q5_K | 2 | Tabelas de embeddings; uma também é usada na saída |
| BF16 | 1 | `per_layer_model_proj.weight` |
| F32 | 283 | Normas, escalas e frequências RoPE |

As duas tabelas Q5_K somam **1.891.631.104 bytes**, aproximadamente
1,89 GB, e dominam o arquivo. Cada linha comprimida tem 1.056 bytes em
`token_embd.weight` e 6.160 bytes em `per_layer_token_embd.weight`.

Os pesos das matrizes IQ2 somam 466.937.856 bytes, contra 1.131.970.560
bytes nominais se essas mesmas matrizes fossem Q4NX. A diferença de
58,75% é uma conta dos pesos elegíveis, não uma redução medida da RAM
total do motor.

O inventário original e sua reclassificação estão em
`artifacts/p4/model-index/`. Alguns campos desse inventário, como
`native_decoder_available`, foram registrados antes do decoder misto e
não representam o suporte executado mais recente. Para esse suporte,
consultar o resultado bruto e a decisão do modelo completo.

## Implementação que passou

1. O loader indexa o GGUF e mantém um único mapeamento somente de leitura
   compartilhado pelos consumidores, sem expandir o modelo inteiro.
2. Embeddings são descompactados na CPU por linha, como consultas de
   embedding no caminho anterior. As tabelas completas não viram arrays
   Q8 ou BF16 residentes.
3. Um decoder NPU trata IQ2_XXS, Q2_K, Q4_K e Q5_K em batches de 4.096
   blocos. Amostras dos 317 tensores quantizados foram conferidas no host
   contra as funções originais GGML; o batch misto também passou na NPU.
4. Cada projeção é temporariamente descompactada na NPU, organizada no
   layout BF16 esperado e consumida pelo GEMM de maior precisão do SDK.
5. Atenção e KV cache reaproveitam o prefill do SDK. Normalizações, RoPE,
   residual e organização de dados mantêm os componentes desse caminho.
6. Para gerar um token, a primeira implementação chama esse mesmo
   prefill com uma entrada de um token. O decode especializado ainda
   precisa substituir essa rota.
7. A head usa a tabela Q5_K de tokens em tiles de 8.192 linhas. Ela não
   expande de uma vez toda a matriz do vocabulário.

O workspace de pesos tem **36 MiB**. Somando os buffers compartilhados de
ativações, saída e transporte do decoder, são aproximadamente **62,7 MiB**.
Isso não inclui KV, demais buffers do SDK ou páginas residentes do GGUF.
Há expansão temporária por matriz em memória externa; **esta rota não
demonstra fusão local completa de todas as projeções**.

As antigas alocações persistentes de projeções Q4NX, PLI e head foram
substituídas por placeholders pequenos, sem valores de pesos Q4NX. As
expansões antigas de pesos do prefill também foram substituídas pelo
workspace compartilhado.

O frontend ainda depende do catálogo/config e abre o header Q4NX existente
por causa da API do SDK. Os valores dos pesos de linguagem usados na nova
rota vêm do GGUF. Essa dependência de empacotamento ainda precisa ser
removida. Imagens e áudio são rejeitados nesta extensão experimental.

## Resultados medidos e seus limites

### Integração anterior: somente embeddings compactos

Nesse teste, as projeções e a head ainda eram Q4NX na NPU. Apenas os
embeddings passaram a vir do GGUF/Q5_K. Foram dez requisições medidas por
braço, além dos warmups, com 32 tokens de saída por requisição.

| Métrica | Baseline Q8 | Embeddings Q5_K |
| --- | ---: | ---: |
| Pico amostrado de PSS | 6,21 GiB | 3,27 GiB |
| Swap do processo | 0 | 0 |
| Decode mediano reportado | 28,30 tok/s | 28,81 tok/s |

A redução de PSS foi **47,37%** nesse recorte. Quatro capturas de embeddings
do motor coincidiram com GGML, em prefill e decode. O baseline completo
foi reutilizado após conferir biblioteca e hashes dos checkpoints.
Essa pequena diferença de velocidade não estabelece ganho de desempenho.

Evidência: [decisão dos embeddings](../artifacts/p4/engine-embeddings/decision.json).

### Integração atual: modelo de texto GGUF completo

| Medição | Resultado |
| --- | ---: |
| Requisições | 2: warmup e uma medida |
| Saída | 4 tokens por requisição; 8 no total |
| Travessias completas | 8, cada uma com as 35 camadas |
| Testes de multiplicação na NPU | 11, com tamanhos reais |
| Chamadas de projeção NPU | 2.475, incluindo self-tests |
| Batches de descompactação | 17.840, incluindo self-tests |
| Pico de PSS amostrado | 1.556.345 KiB, aproximadamente 1,48 GiB |
| Pico de swap do processo | 0 |
| TTFT da requisição medida | 13,21 s |
| Decode reportado pelo FLM | 0,10096 tok/s |

A biblioteca correta estava mapeada no servidor. Os hashes das fontes,
assets e artefatos anteriores foram conferidos, e os picos de memória
foram reconferidos no `memory.jsonl`. A última suíte local passou com
**149 testes host**.

Limites de interpretação:

- As saídas são apenas o prefixo de um bloco Python. Isso não demonstra
  uma função correta nem qualidade de respostas completas.
- A medição de PSS é da árvore de processos, amostrada a cada segundo.
  Não é um pico instantâneo exato nem um censo separado de memória
  device/DMA ou de todo o sistema.
- O smoke test completo usa prompt e comprimento de saída diferentes
  dos testes anteriores. **Não foi estabelecida uma porcentagem pareada
  de redução de RAM para o modelo GGUF completo.**
- O mmap traz páginas conforme são acessadas. Um contexto maior ou mais
  tokens distintos pode aumentar a memória residente; 1,48 GiB não é uma
  garantia de pico para qualquer sessão.

## Descobertas que mudaram o caminho

### Mapear um arquivo comprimido não basta para economizar RAM

O construtor antigo reservava e zerava **1.229.783.040 bytes** só nos
buffers de projeções, antes do carregamento. Acrescentar um loader GGUF
sem substituir essas alocações manteria o custo antigo e acrescentaria
novos dados. A auditoria está em `artifacts/p4/allocation-audit.json`.

As tabelas de embeddings Q8 e suas escalas também reservavam cerca de
**3.095.396.352 bytes**. O acesso às linhas Q5_K retirou essas cópias
residentes e produziu a primeira economia de RAM medida no motor.

### Embeddings e head usam escalas diferentes

O GGUF não inclui os fatores que o checkpoint Q8 já tinha incorporado:
`sqrt(1536)` para tokens e `sqrt(256) = 16` para embeddings por camada.
Esses fatores precisam ser aplicados na consulta. O fator posterior
`1/sqrt(2)` da combinação por camada permanece no SDK, aplicado uma vez.
A head usa os pesos da tabela de tokens sem a escala da consulta de
embeddings. Isso foi conferido no grafo Gemma 4 do GGML fixado.

### Prefill e decode têm caminhos diferentes

Trocar uma projeção no prefill não muda o decode fundido do motor.
Foi necessário adaptar explicitamente o carregamento, as alocações e
o caminho de geração. A rota atual reaproveita o prefill para fechar
primeiro a funcionalidade do modelo completo.

### Layout e precisão fazem parte do contrato

BF16 e BFP16 não são o mesmo formato de memória. Também é necessário
organizar os blocos de pesos na ordem que os DMAs e o GEMM esperam.
O código de packing atual foi compilado no host e conferido byte a byte
contra todo o tensor BF16 de projeção por camada já armazenado pelo SDK.

O primeiro teste do modelo completo passou no decoder, mas falhou na
primeira multiplicação IQ2. A revisão trocou o GEMM para o backend de
maior precisão e passou a testar onze tamanhos reais, em vez de N64.
Essa revisão passou na NPU. **A causa original não foi isolada**, pois
as duas mudanças foram validadas juntas e a saída antiga não foi capturada.

Os testes atuais exigem igualdade exata dos valores BF16 não nulos nas
entradas de base; os dois sinais de zero são equivalentes na soma. Não
foi criada uma tolerância ampla para aceitar resultados divergentes.
Em nova falha, entrada, pesos e saída são gravados em `run-*/diagnostic/`.

### O decode funcional faz trabalho excessivo

O GEMM atual usa padding de **512 linhas**, inclusive quando há apenas um
token novo. Além disso, as matrizes são descompactadas novamente em cada
travessia e há muitas chamadas entre operações. Essa é uma causa
estrutural conhecida de desperdício. Ainda não há um perfil que atribua
uma porcentagem da latência a cada custo.

A próxima implementação deve usar operações para matriz por vetor
(GEMV) no decode e consumir os mesmos pesos compactos. Não se deve
prometer um fator de aceleração antes de medir essa implementação.

## Caminho percorrido

| Etapa | O que foi estabelecido |
| --- | --- |
| P0 | SDK/HRX e NPU funcionais; baseline Qwen 0.6B; override Gemma Q4NX reproduzido. Ganho de prefill, sem economia IQ2 nessa etapa. |
| P1/P2 | Referência IQ2_XXS contra GGML, decoder NPU, vetorização e consumo local de tiles validados em testes isolados. |
| P3 | Projeções IQ2 de prefill/decode e uma camada isolada funcionaram; uma projeção Q de prefill entrou no motor real. Isso ainda não era um modelo IQ2 inteiro. |
| P3.5 | Diagnóstico de integração do decode Q4NX e RMS. Geração com mesmos tokens, mas igualdade estrita de probabilidades/top-5 reprovada; esse resultado permanece como diagnóstico separado. |
| P4, loader | Inventário dos 601 tensores, download completo verificado, mmap e views C++/Python. |
| P4, embeddings | Integração Q5_K no motor, dez gerações por braço e redução de PSS de 47,37% nesse recorte. |
| P4, modelo completo | Smoke test nativo do GGUF de texto passou; qualidade e velocidade útil ainda pendentes. |

O diagnóstico estrito de probabilidades do P3.5 não foi convertido em
aprovação. Tampouco deve voltar a bloquear o caminho GGUF por exigir
igualdade com pesos Q4NX de outra quantização. As novas referências devem
usar os mesmos pesos GGUF e explicitar os tipos e arredondamentos.

## Arquivos para retomar

| Arquivo | Responsabilidade |
| --- | --- |
| [src/iq2/compact_gguf.py](../src/iq2/compact_gguf.py) | Índice GGUF, layouts, mmap e views Python |
| [src/compat/p4_compact_weights.hpp](../src/compat/p4_compact_weights.hpp) | Mapeamento e views C++ compartilhadas |
| [src/compat/p4_embedding.hpp](../src/compat/p4_embedding.hpp) | Consulta Q5_K por linha e escalas de embeddings |
| [src/iq2/gguf_decode.cc](../src/iq2/gguf_decode.cc) | Decoder misto usado na NPU |
| [src/iq2/gguf_operator.py](../src/iq2/gguf_operator.py) | Grafo do decoder em oito cores |
| [src/iq2/gguf_reference.py](../src/iq2/gguf_reference.py) | Referências host e oráculos GGML |
| [src/iq2/full_engine.py](../src/iq2/full_engine.py) | Adaptação da cópia das fontes SDK, alocações e roteamento de decode |
| [src/compat/p4_full_overrides.hpp](../src/compat/p4_full_overrides.hpp) | Integração das projeções, workspace, GEMM, normas e head |
| [src/compat/p4_full_source.cmake](../src/compat/p4_full_source.cmake) | Compilação da cópia das fontes na extensão |
| [scripts/build-p4-full.py](../scripts/build-p4-full.py) | Fixtures, compilação e empacotamento |
| [scripts/p4_full_run.py](../scripts/p4_full_run.py) | Coleta do teste nativo, conferência de hashes e travessias |
| [tests/test_p4_full.py](../tests/test_p4_full.py) | Regressões de decoder, packing, fonte adaptada e critérios de aceite |

A biblioteca aceita no smoke test está em
`artifacts/p4/full-model/bundle/lib/libgemma4e_open_extension.so`.
Seu SHA256 é:

```text
5c830a286bb77507e92194352303c39009d527f78065131b8a88b54392119e9c
```

O bundle possui `extension.json`; os assets e fontes copiadas estão em
`artifacts/p4/full-model/`. A implementação não alterou os fontes do SDK
instalados na `.venv`. Doze artefatos dos experimentos anteriores foram
conferidos e preservados pelo build.

A evidência aprovada mais recente é o resultado bruto do run acima e
`full-model/decision.json`. Notas de fases anteriores e arquivos de
preparação/revisão podem descrever um estado anterior à execução aprovada.

## Comandos de reprodução

No diretório do projeto, para repetir o teste curto na NPU:

```bash
bash scripts/start-p4-full.sh
```

Para gerar mais texto com a mesma rota, existe a opção abaixo, que será
lenta enquanto o decode continuar usando o prefill:

```bash
bash scripts/start-p4-full.sh --tokens 16
```

Para recompilar a extensão e regenerar suas fixtures:

```bash
.venv/bin/python scripts/build-p4-full.py
```

Para executar a suíte host:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

O build usa dois jobs e reaproveita o cache CMake. Os caminhos de bundle
e os hooks de fontes são separados dos bundles anteriores. O novo
trabalho de GEMV deve preservar o bundle completo já aprovado como
controle, em vez de perder essa referência ao alterar o código.

## Próximos passos

Contratos, aceite e evidência de cada etapa em
[PROXIMOS-PASSOS.md](PROXIMOS-PASSOS.md). Atualização: o P4.1 foi integrado
(3,59 tok/s, PSS 1,63 GiB); ver [P4.1-results.md](P4.1-results.md).

1. Implementar o decode de um token com consumidores GEMV dos formatos
   usados pelo modelo, cobrindo também a head Q5_K. O IQ2 GEMV isolado já
   existe em `src/iq2/gemv_operator.py` e `src/iq2/gemv_tile.cc`; não
   presumir que ele já suporta Q2_K, Q4_K e Q5_K.
2. Conferir os novos resultados contra os mesmos pesos GGUF, preservando
   atenção, KV, escalas e dtype. Usar a rota completa atual como controle
   funcional, sem trazer de volta exigências de igualdade com outro
   checkpoint quantizado.
3. Gerar uma resposta curta completa e avaliar sua correção. O prefixo
   de quatro tokens atual não encerra essa validação.
4. Com esse caminho estável, fazer uma comparação de memória com mesmo
   prompt, contexto e comprimento de saída, e medir a velocidade útil.
5. Remover a dependência do header/catálogo Q4NX, melhorar a seleção e
   empacotamento do modelo e só então ampliar o suporte a IQ3 e outras
   variantes/arquiteturas.

Agrupar compilação e checagens locais antes de pedir nova execução ao
usuário. Registrar valores intermediários quando um teste falhar; não
repetir benchmarks longos nem declarar suporte ou ganho sem evidência.

## Documentação complementar

- [Plano de trabalho](PLAN.md).
- [Loader e integração dos embeddings](P4.md).
- [Contrato e execução do modelo completo](P4-full.md).
- [Resultados do baseline Q4NX](P0-results.md).
- [Diagnóstico anterior do decode](P35-engine.md).
