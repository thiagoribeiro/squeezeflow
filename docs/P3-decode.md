# P3.5 — IQ2 na geração de tokens

P3.4 passou para uma Q de prefill na engine real. O decode usa outra
execução: uma camada inteira fundida por token. O operador M=1 passou
isoladamente na NPU em
`artifacts/p3/decode/gemv-20261204T162238.654892Z/result.json`, com
`isolated_M1_GEMV_pass` e `hardware_dispatch: true`.
Ele não substitui o decode do modelo nesta etapa. Compilação inicial registrada em
`artifacts/p3/decode/gemv-20261204T161227.917620Z/result.json`, status
`compile_pass`, `hardware_dispatch: false`.

Oito probes sintéticos e nove Gemma coincidiram em bits com o SDK e com
o modelo host de 64 parciais. Capturas, fontes, imagens, instruções e
as 120 amostras de dispatch foram conferidas na consolidação
`artifacts/p3/decode/gemv-decision.json`. As fontes validadas foram
preservadas em `artifacts/p3/decode/validated-m1-sources/` antes das
adições de diagnóstico.

| Caso | IQ2 completo | Controle SDK BF16 expandido |
| --- | ---: | ---: |
| K512/N128 sintético | 0,131 ms | 0,095 ms |
| K1536/N2048 Gemma Q | 1,292 ms | 0,192 ms |

São medianas de três rodadas de dez chamadas numa sessão. O real IQ2
levou 6,74 vezes o tempo do controle com pesos já expandidos. Não é
uma comparação de tokens/s com o modelo Q4NX. A correção permite
continuar, mas ainda não há vantagem de velocidade. O perfil posterior
abaixo apontou para o decoder como primeiro alvo de otimização.

## Reproduzir a comparação

No terminal do host:

```bash
bash scripts/start-p3-decode-fast.sh
```

Reutiliza o tensor Gemma já adquirido no P3.4 e sua captura de ativações;
não baixa outro modelo nem inicia o servidor FastFlowLM. O caso real é
K1536/N2048, Q da camada 0, com M=1. O controle sintético é K512/N128.
Os resultados ficam em `artifacts/p3/decode/gemv-*/result.json`.
Somente `isolated_M1_GEMV_pass` com `hardware_dispatch: true` aprova
essa prova isolada. `compile_pass` e `host_contract_pass` não a aprovam.

Esse comando compara os decoders atual, unrolled66 e aligned68. Para
repetir somente o teste completo original: `bash scripts/start-p3-decode.sh`.
Para repetir o perfil: acrescentar `--profile` ao comando original.
Sem hardware, compilar as variantes:

```bash
bash scripts/start-p3-decode-fast.sh --compile-only
```

## Operador e critérios

O ABI nativo tem A[K] em BF16, pesos IQ2 compactos e C[N] em BF16. Não
há linhas M adicionais de padding nem matriz de pesos expandida na DDR.
O cache compacto preserva o layout reversível `n8k256-ggml66-v1`.

Oito cores recebem grupos de oito saídas. Cada bloco IQ2 n8/K256 vira
4.096 bytes BF16 locais, consumidos imediatamente por um produto
matriz-vetor. A acumulação mantém 64 parciais FP32 por saída ao longo
de todo K; só a última fatia reduz e arredonda a BF16/RNE. Esse caminho
usa BF16 direto, sem a conversão BFP do prefill. Portanto é outro contrato
aritmético, explicitamente comparado com o `mv` BF16 do SDK fixado.

O controle independente executa `aie.iron.kernels.mv`, row-major,
`vec_size=64`, sobre os mesmos pesos IQ2 dequantizados pelo oráculo GGML.
Ele recebe BF16 expandido apenas para validação. A prova exige igualdade
bit a bit com esse controle e o orçamento numérico original do SDK, sem
ampliação. A tolerância genérica desse `mv` é rtol=0,05/atol=0,5; ela não
substitui a exigência de igualdade em bits. Um modelo host de 64 parciais
e redução por metades fornece diagnóstico adicional, sem alegar emulação
completa da aritmética FP32 da AIE.

Os probes incluem A aleatório, zeros, one-hot em 0/255/256/K−1, troca dos
pesos por escalas zero e restauração. No Gemma, também usam a primeira
linha capturada no prefill aprovado. Essa é uma ativação real, mas **não
é uma captura do decode**. O benchmark ocorre depois da correção, em três
rodadas de dez chamadas, alternando a ordem por seed fixa. A saída é
reconferida após cada rodada. Os tempos primários são dispatch HRX real;
a calibração vazia não serve como critério de correção.

## Memória e DMA compilados

Em ambas as shapes, cada core declara 8.256 bytes de FIFO/scratch mais
4.096 de reserva de dados: 12.352 bytes, 98.816 nos oito cores. O compilador
mediu stack de 1.408 bytes por core; código, stack, alinhamento e runtime
ficam fora daquele total declarado. O scratch não cresce com K/N.

São 17 tarefas DMA em um grupo: uma A compartilhada, oito IQ2 e oito C,
todas aguardadas e liberadas. No Gemma, a programação lê 98.304 bytes de
A, 811.008 de IQ2 e escreve 4.096 de C por chamada. São payloads, não
memória efetivamente reservada pelo runtime. A repete pela dimensão N.
O controle mantém A inteiro no core e lê pesos BF16 expandidos; diferenças
de tempo entre ambos incluem esses cronogramas distintos.

## Diagnóstico na NPU

Além da projeção completa e do SDK, `--profile` adiciona:

- `transfer`: consome os mesmos FIFOs A/IQ2 e escreve zeros, sem decode/MAC.
- `decode_only`: descompacta IQ2 para BF16 local e escreve zeros, sem MAC.
- `mac_only`: calcula com pesos BF16 locais zerados, consumindo o stream
  IQ2 sem descompactá-lo. Deve retornar zeros; não é uma projeção real.

Os modos mantêm o ABI, payloads DMA, 17 tarefas e 12.352 bytes declarados
por core. A auditoria do IR conferiu as chamadas de kernel de cada modo:
decode e MAC no completo; somente zero no transfer; decode e zero no
decode-only; preparação de pesos zero e MAC no MAC-only. Evidência:
`artifacts/p3/decode/profile-build-audit.json`, compilação
`gemv-20261204T162532.652741Z/result.json`, sem despacho em hardware.
Na preparação, os 94 testes host passaram. A execução posterior
`artifacts/p3/decode/gemv-20261204T163122.320707Z/result.json` aprovou
novamente os 17 probes completos e os seis diagnósticos nas duas shapes.
As saídas zero e as 300 amostras temporizadas foram conferidas em
`artifacts/p3/decode/profile-decision.json`, com fontes preservadas em
`validated-profile-sources/` antes da otimização.

| Modo | Sintético K512/N128 | Gemma K1536/N2048 |
| --- | ---: | ---: |
| Completo IQ2 | 0,131 ms | 1,287 ms |
| SDK BF16 expandido | 0,098 ms | 0,192 ms |
| Transferências | 0,097 ms | 0,109 ms |
| Decode sem MAC | 0,121 ms | 1,179 ms |
| MAC com pesos locais zero | 0,101 ms | 0,209 ms |

Antes de medir, os controles devem escrever zero sobre um buffer
inicializado com NaNs e repetir o resultado com outra entrada A. A
projeção completa repete todos os probes anteriores. Os cinco modos
são medidos em ordem embaralhada nas mesmas três rodadas. Nenhuma taxa
de processamento de pesos é atribuída aos modos que não são projeções.

Desabilitar partes muda a sobreposição e a pressão nos FIFOs. Os tempos
não são parcelas aditivas: não subtrair modos para declarar um tempo
exato de decode ou MAC. O decode-only permanecer próximo do completo,
enquanto MAC-only e transfer ficam bem abaixo, torna o decoder o primeiro
alvo. Isso não isola qual instrução do decoder custa mais.

## Comparação dos decoders aprovada

`start-p3-decode-fast.sh` mantém o baseline `vector` de 66 bytes e o
controle BF16 independente do SDK. Acrescenta duas projeções completas:

- `unrolled66`: mesmos blocos GGML66; desenrola explicitamente o laço
  de quatro seletores de grid/sinal, permitindo escalonar as leituras.
- `aligned68`: usa o mesmo desenrolamento e acrescenta dois bytes zero
  após a escala FP16. Os grupos ficam alinhados para leituras de palavras
  de 32 bits. Índices e metadados são os originais, sem mudar a quantização.

Os candidatos mantêm o MAC FP32, sua redução, BF16/RNE, oito cores e
17 tarefas DMA. O preparador muda os bytes compactos uma vez, no cache,
fora da região temporizada. O layout aligned68 tem 835.584 bytes no
Gemma, contra 811.008 no original (+24 KiB, 3,03%). Seu FIFO Q passa de
528 a 544 bytes; o total declarado aumenta de 12.352 para 12.384 bytes
por core (+32). Não há matriz de pesos expandida na inferência nativa.
Esses payloads não equivalem ao consumo de RAM efetivamente alocado.

Os dois parsers C++ foram comparados no host com o oráculo GGML em
40.108.032 pesos cada: todas as combinações de grid/sinal/subescala,
todas as escalas FP16 finitas com as 16 subescalas, aleatórios e o tensor
Gemma inteiro. Os bits BF16 coincidem. A recuperação de todos os bytes
originais e as caminhadas DMA nos limites de K/N também passaram. Os
100 testes host passaram. Evidência: `artifacts/p3/decode/fast-host.json`.

O build `gemv-20261204T163716.805913Z/result.json` tem `compile_pass`,
`hardware_dispatch: false`; ambos os casos e candidatos compilaram.
A execução posterior
`artifacts/p3/decode/gemv-20261204T164030.671249Z/result.json` aprovou
as duas variantes na NPU. Cada uma repetiu os 17 probes com igualdade
ao SDK e ao modelo host em bits; a saída foi reconferida após cada rodada.
As 240 amostras de dispatch, fontes, imagens/instruções, cache reversível
e captura CPU foram conferidos em `artifacts/p3/decode/fast-decision.json`.
As fontes foram preservadas em `validated-fast-sources/`.

| Projeção completa | Sintético K512/N128 | Gemma K1536/N2048 |
| --- | ---: | ---: |
| Decoder original, GGML66 | 0,132 ms | 1,286 ms |
| unrolled66 | 0,130 ms | 1,088 ms |
| aligned68 | 0,131 ms | 1,075 ms |
| SDK BF16 expandido | 0,097 ms | 0,192 ms |

Decisão: usar **unrolled66 na próxima integração M=1**. No real, o
tempo caiu 15,43% frente ao original, mantendo 811.008 bytes compactos
e 12.352 bytes locais declarados por core. As medianas por rodada foram
1,086 / 1,091 / 1,086 ms, contra 1,289 / 1,285 / 1,283 ms do baseline.
No sintético, a diferença é pequena frente à dispersão das amostras.

O aligned68 reduziu mais 1,23% frente ao unrolled66 nessa sessão, por
3,03% adicionais de cache e 32 bytes locais por core. O ganho incremental
pequeno numa única sessão não justifica promovê-lo como padrão deste
trabalho de memória. Ele permanece disponível para outras condições.
O default do benchmark continua `vector`, preservando o controle histórico;
a seleção para a integração fica registrada na decisão.

A projeção selecionada ainda leva 5,68 vezes o tempo do controle BF16
expandido. Esses tempos não medem o modelo inteiro nem decode IQ2 dentro
da engine; não se afirma ganho global de RAM, tokens/s ou qualidade.

## Integração que falta

A auditoria em `artifacts/p3/decode/host-reference.json` fixa os hashes do
SDK e registra os três caminhos: runlist sem preempção (`*_layer_run`),
dispatch imediato com preempção (`*_layer`) e prefill token a token de
prompts curtos (`*_layer_mv`). Os hooks trabalham sobre a camada completa.
`q_swa_proj` pertence ao prefill por chunks e não intercepta esse decode.

No `DecodeLayer`, `design.py::proj_core` percorre q/k/v, o, up/gate e down
nos mesmos workers. `decode_proj_main.cc::proj_accumulate` consome Q4NX;
a saída segue por pares de cores e pacotes para norm/RoPE/atenção.
Após a aprovação isolada, integrar Q IQ2 exige adaptar o stream de pesos
e o worker da camada fundida, preservar a entrada após RMS norm, manter
K/V Q4NX e preservar a ordem dos pacotes antes de norm/RoPE. Também será
preciso provar que o caminho de runlist realmente consome essa saída.
Somente chamar uma GEMV entre duas camadas não substitui a Q interna.

### Próximo contrato de integração

1. Acrescentar um formato explícito IQ2 para Q da camada 0, mantendo K/V
   e demais projeções Q4NX. O descritor atual só distingue Q4NX de BF16;
   não tratar bytes IQ2 como se fossem um bloco Q4NX válido.
2. Adaptar os tiles n8/K256 do operador isolado às 16 unidades de projeção
   do `DecodeLayer`, às bandas de saída e aos pares que formam os pacotes.
   Conferir cada caminhada de pesos e seus offsets antes de despachar.
3. Consumir a ativação produzida pelo RMS norm da própria camada; entregar
   Q ao consumidor existente antes de head norm/RoPE. Validar Q contra
   controle independente com os mesmos pesos IQ2, sem exigir identidade
   com os valores da quantização Q4NX original.
4. Validar primeiro uma camada fundida e seu efeito em x/KV; só depois
   conectá-la ao bundle da engine. O contrato numérico é o BF16/RNE com
   64 parciais FP32 já aprovado. Uma captura de prefill não substitui uma
   captura do decode na aceitação da engine.
5. Conferir o consumo efetivo no runlist e a seleção por camada. Os
   caminhos imediato com preempção e de prompt curto precisam preservar
   seu comportamento ou rejeitar a configuração explicitamente antes do
   despacho, sem executar silenciosamente o kernel incorreto.

O P3.5 completo, modelo IQ2 completo, economia de RAM, tokens/s e qualidade
continuam pendentes. A correção isolada M=1, o perfil e a escolha do decoder
passaram; o próximo marco é a integração da projeção interna da camada.

Essa ponte já foi implementada e compilada: preserva o transporte SDK,
marca explicitamente os quadros Q IQ2 e reutiliza os estágios da camada.
A referência CPU e a execução da camada mista na NPU passaram: 20 checagens
em quatro contextos. O bundle para testar a compatibilidade do motor em
modo Q4NX também compilou, com 110 testes host aprovados. Próximo comando:
`bash scripts/start-p35-engine.sh`. Contratos em [P3-layer.md](P3-layer.md)
e [P35-engine.md](P35-engine.md).
