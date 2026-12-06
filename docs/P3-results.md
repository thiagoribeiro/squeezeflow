# Resultado parcial do P3 — primeira projeção IQ2

Decisão: **P3.4 aprovado para uma projeção Q IQ2 de prefill na engine real**.
A ponte inicial e a projeção com decoder/packing/MAC fundidos executaram
na NPU Krackan via HRX. O novo caminho elimina o peso expandido externo
e preserva os bits do GEMM oficial nas configurações testadas. O P3
completo ainda depende de validação de decode M=1 e ampliação do escopo;
o desempenho da projeção fundida continua exigindo otimização.

O M=1 isolado também passou na NPU, com 17 probes iguais ao SDK em bits.
No Gemma, IQ2 levou 1,292 ms contra 0,192 ms do controle BF16 expandido.
O perfil também passou, apontando para a descompactação como primeiro alvo.
As variantes também passaram na NPU; foi escolhido unrolled66 para a
próxima integração, tempo 15,43% menor no Gemma com os mesmos bytes.
Para repetir: `bash scripts/start-p3-decode-fast.sh`; 100 testes host aprovados,
detalhes em [P3-decode.md](P3-decode.md).

O run integrado `artifacts/p3/prefill/run-20261204T155755.459139Z/result.json`
passou: onze projeções M256/K1536/N2048 iguais ao controle em bits, dez
requisições com 32 tokens gerados e bound original do SDK aprovado na
captura real. Consolidação com hashes conferidos:
`artifacts/p3/prefill/prefill-decision.json`. Somente Q da camada 0 no
prefill usa IQ2; sem conclusão de ganho de RAM ou velocidade do modelo.

## Evidências

`artifacts/p3/npu-20261204T103753.566042Z/result.json` tem
`projection_bridge_pass`, `hardware_dispatch: true`, SDK 0.1.0 e runtime HRX.

- Seis controles nativos de BFP16 passaram byte a byte, incluindo zeros
  com sinal, mantissas conhecidas, valores aleatórios e escalas extremas.
- Quatro cargas do conversor IQ2/BFP passaram byte a byte contra o SDK:
  escalas extremas, cobertura completa de índices/sinais/subescalas,
  matriz retangular sintética e tensor GGUF real.
- As projeções `M=256,K=512,N=128` e `M=256,K=1024,N=1024` passaram. Os
  bytes reorganizados coincidem com `ProjectionGEMM.pack_b(W.T)` e a saída
  é bit a bit igual ao GEMM de controle com esses bytes.
- A comparação com `A @ W.T`, usando os mesmos pesos BF16, passou pelo
  bound oficial do SDK sem mudanças: 32.768 elementos no caso sintético
  e 262.144 no real, sem violações. Esse resultado não significa erro
  zero contra a matmul BF16: o caminho inclui conversão BFP16.
- O teste one-hot recuperou exatamente os valores BFP da coluna esperada
  de W, com zeros de sinais diferentes tratados como valores iguais.
- As saídas permaneceram corretas após as chamadas temporizadas. Os
  hashes das fontes e da fixture foram conferidos. O manifesto consolidado
  está em `artifacts/p3/bridge-decision.json`.

## Custos no tensor real

Pesos de `blk.0.attn_k.weight`, 1024 × 1024. Dispatch é o tempo completo
de submissão até completion, incluindo overhead do host/driver. As etapas
foram medidas separadamente, portanto não somar suas medianas como se
fossem uma medição de latência de pipeline ou de inferência.

| Etapa | Tempo | Medida |
| --- | ---: | --- |
| IQ2 → BF16 local → BFP16 | 2,973 ms | Mediana de dez dispatches |
| Reorganização dos blocos na CPU | 0,632 ms | Uma chamada medida |
| ProjectionGEMM, M=256 | 0,213 ms | Mediana de dez dispatches |

A cópia CPU foi uma única amostra; o benchmark veio de uma sessão. Os
dados indicam a preparação dos pesos como principal custo desta ponte.
O GEMM isolado rápido não deve ser apresentado como tempo do caminho IQ2.
Esse custo motivou o experimento fundido abaixo, que produz o layout
localmente e distribui o decoder.

No tensor real, o erro adicional BFP contra os pesos BF16 teve máximo
absoluto de 0,0036621 e média de 0,0002286 na referência host. A projeção
nativa contra a matmul BF16 teve erro máximo absoluto de 0,1875 e média
de 0,011087, dentro do bound oficial. Erro de conversão e erro da projeção
permanecem métricas separadas; não são avaliações de qualidade do LLM.

## Memória e limites

O payload real tem 270.336 bytes IQ2. Cada cópia BFP ocupa 1.179.648 bytes.
O conversor não escreve o tensor BF16 completo em DDR, mas esta ponte
materializa o BFP completo e usa cópias host/device para reorganizar seus
blocos. A referência host ainda mantém 2 MiB de pesos BF16 para conferir
as saídas. O teste de controle também tem buffers próprios.

A soma dos FIFOs e reservas de dados dos dois Workers do conversor ficou
fixa em 12.048 bytes entre as cargas testadas. Esse total exclui stack,
código, páginas, intermediários BFP externos e buffers do runtime.
O SHA-256 do BFP nativo em ordem `(N,K)` para o tensor real é
`6d90a1ef9fe1db2272b9571be11e8a0190fef1c5e024cceae9985a53d41553bc`,
conferido contra o encoder host a partir da fixture original.

Assim, P3.1 e P3.2 passaram para a ponte isolada M=256. O caminho P3.3
fundido também passou no hardware, conforme a seção seguinte. Integração
de prefill P3.4 e decode P3.5 continuam pendentes. Não houve carregamento de um LLM,
troca de projeção no engine, demonstração de economia total de RAM ou
medição de tokens/s.

## P3.3 — projeção fundida aprovada na NPU

O protótipo com decoder, packing BFP e MAC no mesmo core compilou em
1/4/8 cores para as duas matrizes acima. Uma shape menor M64/K256/N64
também compilou. Evidência:
`artifacts/p3/fused-npu-20261204T111405.134219Z/result.json`, com
`compile_pass` e `hardware_dispatch: false`.

O ABI tem somente A, pesos IQ2 e C. O programa declara 19.744 bytes de
FIFOs/scratch e 4.096 bytes de reserva de dados por core, total 23.840,
independente de M/K/N entre as shapes compiladas. Não há peso expandido
em DDR. Esse total exclui código, stack, gaps/alinhamento e runtime.
O contrato host de ordem dos blocos e DMA passou nas duas matrizes,
e os 65 testes passaram. A execução nativa posterior está em
`artifacts/p3/fused-npu-20261204T112129.117868Z/result.json`, com
`fused_projection_pass` e `hardware_dispatch: true`. Os hashes das fontes,
da fixture e as alocações compiladas foram conferidos na consolidação
`artifacts/p3/fused-decision.json`.

Passaram seis tiles BFP locais, byte a byte, e seis configurações M256
(duas matrizes × 1/4/8 cores), todas com zero diferenças de bits contra
o GEMM de controle. O bound SDK contra matmul BF16 passou sem mudanças.
One-hot, zeros, igualdade entre contagens de cores e repetição após as
chamadas temporizadas passaram. No tensor real, o erro contra a matmul
BF16 foi máximo 0,1875 e média 0,0112912, incluindo a conversão BFP.
A matriz sintética usa escalas de grande amplitude; seu erro absoluto
não deve ser interpretado como erro observado nos pesos reais.

### Latência medida

Dispatch inclui submissão até completion, decoder IQ2, packing local,
MAC e DMA do caminho fundido. A tabela usa a mediana das 30 amostras,
obtidas em três rodadas de dez chamadas em uma única sessão.

| Configuração | Sintética M256/K512/N128 | Real M256/K1024/N1024 |
| --- | ---: | ---: |
| IQ2 fundido, 1 core | 1,603 ms | 46,958 ms |
| IQ2 fundido, 4 cores | 0,561 ms | 6,576 ms |
| IQ2 fundido, 8 cores | 0,385 ms | 3,873 ms |
| Controle SDK, BFP já preparado | 0,139 ms | 0,218 ms |

O controle não inclui decode IQ2 ou preparo dos pesos. No caso real,
as medianas por rodada variaram entre 26,003 e 58,741 ms em um core,
e entre 6,560 e 12,491 ms em quatro cores. Oito cores ficaram entre
3,849 e 3,900 ms nas medianas, com outliers de até 8,403 ms nas chamadas.
Essa dispersão impede atribuir uma razão de escalabilidade limpa ao
número de cores. Não há medição comparável do pipeline completo da ponte
anterior; somar suas medianas não demonstraria aceleração do novo caminho.

O objetivo desta entrega foi atingido para a projeção isolada: pesos
comprimidos como entrada, sem matriz de W expandida em DDR e com tiles
locais fixos. O benchmark não demonstra economia total de RAM do modelo,
pois o teste mantém controles BF16/BFP e cópias próprias. A preparação
inicial do cache continua sendo uma permutação CPU dos blocos IQ2;
não há reorganização BFP por dispatch.

O próximo trabalho é medir os custos de DMA/sincronização e testar maior
reutilização de A antes de avaliar desempenho na integração. O tráfego
de A varia com o broadcast e os pesos são relidos a cada M64; os custos
derivados do cronograma estão em [P3.md](P3.md). Para repetir:
`bash scripts/start-p3-fused.sh`.

## Reutilização de pesos — ganho medido no caminho IQ2

O experimento seguinte passou na NPU com `tiled_experiment_pass` em
`artifacts/p3/tiled-npu-20261204T113856.095846Z/result.json`.
O consolidado `artifacts/p3/tiled-decision.json` registra hashes conferidos
das fontes e fixture, alocações compiladas e as 780 amostras de dispatch.
São seis projeções completas, 18 controles diagnósticos e um probe M512.
Todas as projeções coincidiram bit a bit com o SDK, mantiveram seu bound
numérico e passaram one-hot, zeros e repetição. O probe M512 coincidiu
com duas chamadas independentes do controle SDK M256 concatenadas.

As variantes M128/M256 reutilizam o tile W por mais linhas antes de
carregar o próximo. A variante M256 descompacta cada peso uma vez no
caso real M256, contra quatro vezes em M64; os grupos sincronizados
caem de 64 para 16. As leituras de A permanecem em 8.388.608 bytes pelo
cronograma. Não há peso expandido em DDR nem permutação BFP na CPU.

### Projeções completas, oito cores

Medianas das 30 chamadas por configuração, em três rodadas na mesma
sessão. O tempo IQ2 inclui decode, packing local, MAC, DMA e overhead
de dispatch. O controle SDK recebe BFP preparado e não inclui IQ2.

| Configuração | Sintética M256/K512/N128 | Real M256/K1024/N1024 | Bytes locais/core |
| --- | ---: | ---: | ---: |
| IQ2, bloco M64 | 0,385 ms | 3,906 ms | 23.840 |
| IQ2, bloco M128 | 0,273 ms | 2,663 ms | 36.128 |
| IQ2, bloco M256 | 0,220 ms | 1,994 ms | 60.704 |
| Controle SDK, BFP preparado | 0,136 ms | 0,213 ms | Fora da comparação de scratch IQ2 |

M256 foi 1,959× mais rápido que M64 no tensor real, reduzindo o tempo em
48,95%. No sintético, o ganho foi 1,749×. O baseline M64 foi medido nessa
mesma execução; o ganho não depende de comparar sessões distintas.
As medianas por rodada no caso real M256 foram 1,998 / 1,992 / 1,999 ms,
com mínimo 1,973 e máximo 2,102 ms entre as 30 chamadas. É uma única
sessão, ainda sem generalização a outras shapes ou uso concorrente.

O orçamento local cresce com o bloco escolhido, mas fica limitado a
esse tile. M256 usa 485.632 bytes declarados nos oito cores, incluindo
as reservas de dados. Código, stack, gaps/alinhamento e runtime ficam
fora dessa soma. Os payloads locais de cada modo diagnóstico coincidem
com os do modo completo de mesmo tile; o stack medido pelo compilador
varia com o modo. O teste mantém pesos expandidos para referência e
controle, portanto não mede a economia total de RAM de um modelo.

### Controles de custo, tensor real

| Modo diagnóstico | M64 | M128 | M256 |
| --- | ---: | ---: | ---: |
| Transferências e saída zero | 2,118 ms | 1,471 ms | 1,312 ms |
| Transferências + decoder/packing, sem MAC | 3,256 ms | 2,003 ms | 1,380 ms |
| Transferências + MAC com W local zero, sem decoder | 2,447 ms | 1,976 ms | 1,684 ms |

Esses modos consomem os mesmos FIFOs e produzem zeros por definição;
não representam cálculos válidos do modelo. Desabilitar trabalho altera
backpressure e sobreposição. Os tempos não são parcelas aditivas e não
devem ser subtraídos para atribuir um custo exato ao decoder ou ao MAC.

Mesmo sem decoder/MAC, M256 ainda leva 1,312 ms. Isso sugere investigar
o cronograma de transferências/sincronização e maior reutilização de A
antes de concentrar o próximo ciclo apenas no decoder. A comparação
com o SDK preparado também mostra espaço de otimização: a projeção IQ2
completa ainda leva cerca de 9,34× o dispatch desse controle.

A escolha atual é M256 para essa projeção M256, preservando M64 como
baseline. Integração na engine, M=1, IQ3, RAM total e tokens/s continuam
pendentes. Para repetir: `bash scripts/start-p3-tiled.sh`.

## DMA agrupado — ganho adicional sem mudar o cálculo

A compilação inicial foi preservada em
`artifacts/p3/batched-npu-20261204T115000.734375Z/result.json`, com
`compile_pass` e `hardware_dispatch: false`. O contrato host das duas
fixtures e os 75 testes passaram. A variante herda o mesmo grafo de
cálculo e troca somente a sequência de transferências.

A auditoria confirmou o mesmo PDI, byte a byte, em cada comparação.
No caso real, o novo fluxo usa um grupo de 17 tarefas contra 16 grupos
de 17, todas aguardadas/liberadas. Os comandos compilados caíram de
44.624 para 2.804 bytes. A, IQ2 e C mantêm a mesma quantidade de dados;
o footprint continua 60.704 bytes locais/core, sem W expandido externo.

A execução nativa passou em
`artifacts/p3/batched-npu-20261204T115910.410860Z/result.json`, com
`batched_experiment_pass` e `hardware_dispatch: true`. O consolidado
`artifacts/p3/batched-decision.json` confere as fontes, fixture, alocações,
PDI e as 300 amostras de dispatch. Passaram quatro projeções completas,
com os mesmos bits do SDK e seu bound original, e quatro controles de
transferências. One-hot, zeros, troca dos pesos por escalas zero e
restauração dos pesos originais também passaram, incluindo repetição
depois das chamadas temporizadas.

### Latência na mesma sessão

Medianas das 30 chamadas por configuração, em três rodadas, com ordem
embaralhada por seed fixa. O caminho completo inclui IQ2, packing local,
MAC e DMA; o controle SDK recebe BFP preparado e não inclui o custo IQ2.

| Configuração | Sintética M256/K512/N128 | Real M256/K1024/N1024 |
| --- | ---: | ---: |
| M256 anterior, grupos separados | 0,223 ms | 2,050 ms |
| M256, um fluxo agrupado | 0,206 ms | 1,650 ms |
| Controle SDK, BFP preparado | 0,140 ms | 0,209 ms |

No caso real, o novo fluxo foi 1,243× mais rápido, reduzindo o tempo em
19,54%, sem aumentar os 60.704 bytes locais/core. As medianas por rodada
foram 1,652 / 1,654 / 1,645 ms; as 30 amostras ficaram entre 1,637 e
1,749 ms. No sintético, a redução foi 7,57%. É uma única sessão; o ganho
vem da comparação com o baseline executado nessa mesma sessão.

O controle somente de transferências caiu de 1,339 para 0,896 ms no caso
real, mantendo as mesmas quantidades de dados. Ele retorna zeros e não
representa uma projeção válida. Diferenças entre modos não são parcelas
aditivas do custo do caminho completo.

O novo fluxo agrupado é a escolha atual para as duas projeções testadas.
Ainda há 8 MiB de leituras de A para uma entrada lógica de 512 KiB na
matriz real: ela é relida 16 vezes. A hipótese foi testada no experimento
de cache abaixo, sem ganho de latência completa. O cronograma exige
um único tile M por chamada, aqui M256. Integração na engine, M=1, IQ3,
RAM total e tokens/s continuam pendentes.

Para repetir: `bash scripts/start-p3-batched.sh`. Detalhes em [P3.md](P3.md).

## Cache de entrada na MemTile — correção aprovada, sem ganho de tempo

Compilação aprovada em
`artifacts/p3/cached-npu-20261204T121334.627363Z/result.json`, com
`compile_pass` e `hardware_dispatch: false`. O contrato host e os 80 testes
passaram. A execução nativa posterior está em
`artifacts/p3/cached-npu-20261204T121743.368520Z/result.json`, com
`cached_experiment_pass` e `hardware_dispatch: true`.

A variante carrega A uma vez por chamada e a reutiliza na MemTile. O
payload DDR de A no caso real cai por construção de 8 MiB para 512 KiB;
o fluxo interno aos cores ainda move 8 MiB. Isso acrescenta um cache de
512 KiB, mantendo 60.704 bytes por core, e leva o total declarado na NPU
a 1.009.920 bytes, fora código, stack, alinhamento e runtime. O cache é
recarregado em cada chamada, não somente no warmup. Não há W expandido
externo nem transformação de A na CPU.

A imagem aritmética externa IQ2/BFP/MAC foi conferida byte a byte contra
o baseline. A imagem de configuração e a sincronização mudam: há DMA
estático na MemTile e um anel de duas fatias A por core. Duas partes de
até 256 KiB contornam o limite de comprimento de cada BD. Os locks só
publicam o cache após a carga completa e impedem sobrescrita enquanto
há replays pendentes. Todas as 17 tarefas host são aguardadas/liberadas.

Os buffers compilados não se sobrepõem e ficam dentro dos limites locais
dos cores e da MemTile. O teste host reconstrói o stream anterior a partir
dos descritores reais de carga e replay, incluindo transições de K/N.
O teste nativo aprovou quatro projeções completas, iguais aos bits do SDK
e dentro do bound original, mais quatro controles diagnósticos. One-hot,
zeros, troca de A/pesos, restauração e repetição após o benchmark passaram.
A consolidação `artifacts/p3/cached-decision.json` confere hashes das fontes
e fixture, objetos aritméticos, alocações e as 300 amostras temporizadas.

### Comparação na mesma sessão

Medianas de três rodadas de dez chamadas, em ordem embaralhada. O cache
é recarregado em toda chamada, não fica preparado somente no warmup.

| Configuração | Sintético M256/K512/N128 | Real M256/K1024/N1024 |
| --- | ---: | ---: |
| Agrupado sem cache, completo | 0,207 ms | 1,639 ms |
| Cache MemTile, completo | 0,224 ms | 1,663 ms |
| Controle SDK, BFP preparado | 0,142 ms | 0,213 ms |
| Sem cache, somente transferências | 0,164 ms | 0,898 ms |
| Cache, somente transferências | 0,168 ms | 0,728 ms |

A mediana completa com cache ficou 1,44% maior no real e 8,16% maior no
sintético. No real, as medianas por rodada foram 1,664 / 1,663 / 1,657 ms
com cache, contra 1,644 / 1,636 / 1,636 ms sem cache. É uma única sessão;
o resultado é ausência de vantagem demonstrada nas shapes testadas.
O ganho do controle de transferências no real não deve ser apresentado
como ganho da projeção: os modos não são parcelas aditivas. O benchmark
também não isola qual parte da nova rota/sincronização explica o resultado.

Decisão: manter o fluxo agrupado sem cache como caminho selecionado.
O cache preserva a correção e reduz o payload DDR programado, mas ocupa
512 KiB adicionais no caso real sem reduzir a latência completa. O teste
permanece disponível para investigação, sem generalizar esse resultado
para outras shapes ou condições de concorrência.

O próximo marco é P3.4: estabelecer o contrato de carregamento do peso
compacto e conectar uma projeção de prefill na engine FastFlowLM. Não
substituir pesos de um modelo pelos de outro nem tratar um teste isolado
como suporte de modelo completo. M=1, IQ3, RAM total e tokens/s continuam
pendentes. Para repetir o cache: `bash scripts/start-p3-cached.sh`.
Limites e procedimentos estão em [P3.md](P3.md).

## Preparação do hook de prefill — compilação aprovada

Foi compilado um bundle separado para substituir somente a projeção Q
da camada 0 do Gemma E2B por IQ2, M256/K1536/N2048. Evidência:
`artifacts/p3/prefill/build.json`, status `extension_built`,
`hardware_dispatch: false`. A biblioteca P0 permaneceu com o mesmo hash.
Os 85 testes host iniciais passaram, incluindo pacote binário/C++ e extração GGUF
nomeada. A origem e a orientação do peso Q foram auditadas em
`artifacts/p3/prefill/source-audit.json`.

Na preparação, P3.4 ainda aguardava a execução integrada. Para repetir:
`bash scripts/start-p3-prefill.sh`. O teste compara cada saída IQ2 ao
GEMM oficial usando os mesmos pesos IQ2 dequantizados, captura ativações
reais para o bound SDK e confirma a biblioteca carregada e as conclusões
NPU. Não usa o tensor Qwen na engine Gemma.

Será um modelo híbrido de correção: uma projeção de prefill IQ2, demais
operações e decode Q4NX. Mantém alocações antigas e um controle BFP,
portanto não demonstra economia global de RAM, ganho de velocidade ou
qualidade de um modelo IQ2 completo. Detalhes e limites em [P3.md](P3.md).

### Primeira execução integrada: diagnóstico do controle BFP

O tensor Gemma real foi extraído (811.008 bytes IQ2). A primeira chamada
do run `artifacts/p3/prefill/run-20261204T154137.283304Z` chegou à projeção
nativa, mas a comparação C++ abortou a requisição com HTTP 500.

A captura independente de A/Q mostrou que o IQ2 passou no bound original
do SDK: zero violações em 524.288 elementos, erro absoluto máximo 8.
O controle falhou em 107.362 elementos, erro máximo 1.204. A causa foi
empacotar o BFP com `ct_k=16` do teste isolado para o GEMM oficial da
engine, que exige `ct_k=128`. A reconstrução CPU da leitura incorreta
reproduziu o controle com erro absoluto máximo 1. Evidência e hashes:
`artifacts/p3/prefill/packing-diagnosis.json`. Isso valida o diagnóstico,
sem aprovar a geração completa ou a comparação bit a bit corrigida.

Preparador e compilador agora compartilham a factory oficial; o manifesto
fixa a geometria/hash e o launcher rejeita controles antigos. O pacote foi
regenerado, preservando o tensor IQ2 e seu payload compacto. Os 87 testes
host passaram, incluindo regressão que distingue packing 16/128 em pesos
assimétricos e rejeita manifestos antigos. Nenhuma tolerância foi ampliada.
Repetir `bash scripts/start-p3-prefill.sh`; reutiliza o tensor já baixado.

### Repetição integrada aprovada — P3.4

`artifacts/p3/prefill/run-20261204T155755.459139Z/result.json` tem
`single_prefill_projection_integration_pass` e `hardware_dispatch: true`.
A biblioteca candidata foi confirmada no processo do servidor. O log
registra onze conclusões consecutivas da Q da camada 0, incluindo warmup,
com estado completed e 524.288 elementos iguais em bits por chamada.
As dez requisições terminaram no limite configurado de 32 tokens.

A captura de Q nativo e controle tem o mesmo SHA256. A referência CPU com
o bound original do SDK passou novamente: 524.288 elementos, zero violações,
erro absoluto máximo 8 contra a matmul BF16. O BFP foi recalculado pela
factory oficial e coincide com o arquivo instalado. Os hashes do pacote,
fontes registradas no build, biblioteca, imagens/instruções compiladas,
capturas e assets instalados foram conferidos na consolidação
`artifacts/p3/prefill/prefill-decision.json`.

P3.4 está aprovado no escopo camada 0/Q/M256/K1536/N2048. É uma única
projeção de prefill em modelo híbrido; as dez gerações curtas de um único
prompt não avaliam qualidade de um modelo IQ2. O modo compare conserva
Q4NX/intermediários antigos e calcula um controle adicional. Seus tempos
e memória não demonstram vantagem de produção. O próximo marco é P3.5:
projeção isolada IQ2 M=1 e auditoria do hook/runlist de decode, seguidas
de integração comprovada na geração de tokens.

## Preparação M=1 — compilação aprovada, hardware pendente

`artifacts/p3/decode/gemv-20261204T161227.917620Z/result.json` tem
`compile_pass`, `hardware_dispatch: false`, casos K512/N128 e Gemma Q
K1536/N2048. Native e controle usam oito cores. A assinatura nativa é
A[K]/IQ2/C[N], sem padding de M ou peso expandido externo. O controle
executa o `mv` BF16 original do SDK com pesos IQ2 dequantizados pelo GGML.
O contrato é BF16/RNE e acumulação FP32, sem BFP nesta projeção M=1.

Ambos os casos IQ2 declaram 12.352 bytes por core incluindo reserva de
dados, com stack medida de 1.408 bytes adicional e 17 tarefas DMA por
chamada, todas aguardadas/liberadas. Esses são números de compilação,
sem evidência de desempenho ou correção numérica nativa. O verificador
de alocações compartilhado passou a reconhecer BF16 além de inteiros,
FP32 e BFP opaco; seu teste inclui essa representação.

O contrato host `artifacts/p3/decode/host-reference.json` confere a ordem
dos pesos nos streams reais, a repetição de A, a cobertura única de C,
o controle independente e os call sites do decode no SDK fixado. O
modelo aritmético host passou no orçamento original do SDK com entradas
aleatórias e uma linha do prefill real (`host-math.json`). São provas
host; a linha real não foi capturada no decode. Os 93 testes passaram.

O próximo gate é `isolated_M1_GEMV_pass` na NPU. A integração posterior
exige alterar Q no worker/stream da camada fundida, preservando K/V,
norm/RoPE e os pacotes da execução, e provar o consumo no runlist.
O operador isolado não altera o decode Q4NX do modelo. Procedimento e
limites em [P3-decode.md](P3-decode.md).

## M=1 isolado aprovado — perfil de custos preparado

`artifacts/p3/decode/gemv-20261204T162238.654892Z/result.json` tem
`isolated_M1_GEMV_pass`, `hardware_dispatch: true`. Oito probes sintéticos
e nove Gemma passaram, incluindo one-hot nas bordas K255/K256, zeros,
troca/restauração de pesos e a linha real de prefill. Todos coincidem em
bits com o controle SDK e com o modelo host de 64 parciais. A captura
persistida passou novamente na referência CPU e no bound SDK original.

As imagens/instruções, fontes fixadas, payloads e as 120 amostras de
dispatch foram conferidas em `artifacts/p3/decode/gemv-decision.json`.
As fontes anteriores à adição dos controles foram preservadas em
`artifacts/p3/decode/validated-m1-sources/`. O Gemma teve mediana IQ2 de
1.291,547 µs contra 191,588 µs do controle BF16: 6,74 vezes o tempo.
No sintético, foram 130,573 µs contra 95,187 µs. São três rodadas de dez
chamadas, numa sessão; não se traduzem diretamente em tokens/s.

Decisão: correção M=1 aprovada; diagnosticar os custos antes de escolher
otimização/integração. O decode da engine ainda é Q4NX. A comparação
isolada não demonstra economia de RAM ou ganho de velocidade do modelo.

Os modos transfer/decode-only/MAC-only foram adicionados ao mesmo
cronograma e compilaram nos dois casos. O build
`artifacts/p3/decode/gemv-20261204T162532.652741Z/result.json` tem
`compile_pass`, sem despacho. Todos mantêm 17 tarefas, ABI A/IQ2/C e
98.816 bytes locais declarados no array. A auditoria
`profile-build-audit.json` confirma as chamadas preservadas no IR.
Os 94 testes host passaram. O teste na NPU aguarda
`bash scripts/start-p3-decode.sh --profile`. Esses diagnósticos retornam
zeros e não são projeções; seus tempos não devem ser subtraídos como
parcelas aditivas do custo completo.

## Perfil M=1 aprovado — candidatos do decoder compilados

O run `artifacts/p3/decode/gemv-20261204T163122.320707Z/result.json`
tem `isolated_M1_GEMV_pass`, `profile_diagnostics: true` e despacho
confirmado na NPU. Os 17 probes completos passaram de novo e os seis
modos diagnósticos escreveram zeros sobre o sentinel de NaNs, incluindo
troca de A e repetição após as medições. Consolidação com as 300 amostras
e fontes verificadas: `artifacts/p3/decode/profile-decision.json`.

No Gemma, completo 1.286,627 µs, decode-only 1.178,576 µs, MAC-only
209,135 µs e transferência 108,748 µs. SDK BF16 expandido: 192,358 µs.
Não são parcelas aditivas. O decode-only próximo do completo indica a
descompactação como primeiro alvo, sem isolar uma instrução específica.

Foram preparados unrolled66 (desenrolamento dos quatro seletores) e
aligned68 (mesmo desenrolamento e dois bytes zero por bloco para ler
palavras alinhadas). Os valores IQ2 e a aritmética do MAC não mudam.
A referência host conferiu 40.108.032 pesos por candidato contra GGML,
incluindo o tensor Gemma completo. Os 100 testes host passaram.
Compilação: `artifacts/p3/decode/gemv-20261204T163716.805913Z/result.json`,
`compile_pass`, sem despacho. O alinhado acrescenta 24 KiB ao payload
Gemma e 32 bytes de FIFO local por core. Não se afirma ganho de tempo
antes da execução. Próximo comando: `bash scripts/start-p3-decode-fast.sh`.

## Candidatos aprovados — selecionado unrolled66 para integração M=1

`artifacts/p3/decode/gemv-20261204T164030.671249Z/result.json` passou
com `decoder_comparison: true` e despacho real. Cada candidato coincidiu
em bits com o SDK nos oito probes sintéticos e nove Gemma, incluindo
zeros, one-hot, escala zero e restauração. O modelo host também coincidiu.
A consolidação `artifacts/p3/decode/fast-decision.json` confere hashes,
cache reversível, a captura CPU e as 240 amostras de dispatch. As fontes
estão preservadas em `validated-fast-sources/`.

| Projeção completa | Sintético | Gemma Q |
| --- | ---: | ---: |
| Original GGML66 | 132,021 µs | 1.286,461 µs |
| unrolled66 | 130,098 µs | 1.087,937 µs |
| aligned68 | 130,959 µs | 1.074,592 µs |
| Controle BF16 expandido | 97,447 µs | 191,608 µs |

Selecionado unrolled66 para a próxima integração: 15,43% menos tempo no
real, mantendo payload de 811.008 bytes e orçamento local de 12.352 bytes
por core. Aligned68 acrescenta 3,03% ao cache e melhora mais 1,23% no real
nessa sessão; não promovido. No sintético, diferenças pequenas diante da
dispersão não justificam uma conclusão forte. O benchmark conserva o
decoder original como controle, sem mudar seu default implicitamente.

O resultado é de uma projeção isolada e uma sessão. Unrolled66 continua
5,68 vezes mais lento que o controle expandido; não é uma melhoria de
tokens/s do modelo. O próximo marco é o contrato misto Q IQ2/KV Q4NX e
a substituição da projeção interna da camada fundida, com a saída Q
consumida antes de norm/RoPE. O P3.5 completo continua pendente.

## Camada fundida preparada — compilação e referência CPU aprovadas

`artifacts/p3/layer/fused-20261204T170003.753212Z/result.json` tem
`compile_pass` e `hardware_dispatch: false`. O array misto reutiliza o
DecodeLayer inteiro, substituindo o kernel de projeção para consumir Q
IQ2 explicitamente marcada em quadros de transporte. Demais formatos
usam Q4NX. Os stores/pacotes, outros estágios e runtime são do SDK.
Foram conferidos ABI, imagens/IR, 16 unidades de projeção, 64 call sites
e 16 scratch buffers de 13.120 bytes. Não é memória local total.

A referência CPU troca apenas o produto Q marcado como IQ2, usando o
oráculo GGML e o modelo de 64 parciais; o SDK instalado não é modificado.
`artifacts/p3/layer/host-reference.json` prova roundtrip, sensibilidade
da saída a Q real/zero e K/V inalterado na referência. Os 105 testes
passaram, incluindo cabeçalhos/padding, ordem dos pares de consumidores,
referência híbrida e critérios oficiais fixados por blob Git.

O teste na NPU exigirá passthrough Q4NX idêntico ao SDK, referências de
x/KV nos limites originais e K/V idêntico quando só Q muda, além de zero-Q
e restauração. Contextos 37/511/512/700 cobrem início e wrap da janela.
O tensor Q é Gemma real; os demais pesos/entradas são sintéticos com
marcadores de atenção. A ponte mantém quadros Q4NX de 5.120 bytes, com
2.112 bytes IQ2 úteis por quadro; não demonstra economia de RAM ou
tokens/s. Ainda não está ligada ao servidor. Executar
`bash scripts/start-p3-layer.sh`; detalhes em [P3-layer.md](P3-layer.md).

## Camada IQ2 aprovada na NPU; bundle do motor compilado

`artifacts/p3/layer/fused-20261204T170845.975682Z/result.json` tem
`isolated_fused_IQ2_Q_layer_pass`, despacho confirmado e 20 checagens
nos contextos 37/511/512/700. O passthrough Q4NX foi idêntico ao SDK em
bits. K/V não mudou quando só Q mudou, zerar Q alterou x e restaurá-la
repetiu os bits. Nas Q reais, maior L2 relativo de x: 0,004049, dentro
do limite original 0,01; K/V exato contra CPU. A consolidação
`artifacts/p3/layer/layer-decision.json` verificou fontes/imagens/IR e
recalculou a referência das quatro capturas. Aprova a camada isolada,
com Q real e restante sintético; sem economia de RAM demonstrada.

O bundle seguinte está em `artifacts/p3/engine-bridge/bundle/`.
`build.json` tem `extension_built`, sem despacho. Quatro tipos de camada
compartilham a imagem mista e usam seus próprios geradores correspondentes.
Os buffers/índices do motor permanecem originais, incluindo KV compartilhado.
Uma cópia da unidade de tradução recebe só duas observações: depois do
embedding e depois do wait das camadas. O SDK instalado não foi editado.
P0, imagem original de layer e extensão de prefill mantiveram os hashes.
Os 110 testes host passaram, incluindo isolamento do cache CMake e o
padding real do x de decode (8.192 elementos, 4.608 semânticos).

Próximo: `bash scripts/start-p35-engine.sh`. Esse teste ainda usa Q4NX nos
dois braços, exige texto/tokens/top-5 dentro da repetição do baseline e
conclusões reais do runlist, e captura entradas reais do decode. Só após
a compatibilidade será injetada Q IQ2 numa cópia exclusiva para decode;
o mesmo proj_weights original também alimenta o prefill e não deve ser
marcado em lugar. Não há aprovação de IQ2 no servidor nesta etapa.
Detalhes em [P35-engine.md](P35-engine.md).

## Motor terminou a geração; diferença numérica em investigação

Após corrigir o adaptador de tipos, `run-20261204T202618.139763Z`
terminou warmup e dez gerações: 341 etapas de decode confirmadas e
captura real da camada 0. Todos os 32 tokens coincidiram em cada par.
Logprobs e parte dos conjuntos top-5 diferiram: máximos 0,010400772
para o token selecionado e 2,0 entre alternativas comuns, contra zero
na repetição do baseline. A integração foi reprovada pelo critério
original; o ganho de desempenho não está aprovado e os pesos de decode
ainda são Q4NX.

O diagnóstico original/IRON padrão/array modificado usa os mesmos
buffers reais, duas execuções independentes por implementação e os
limites oficiais de referência CPU. Compilação, três transações e CPU
finita foram verificados em `diagnosis-20261204T203338.837967Z`; falta
executar na NPU com `scripts/start-p35-diagnose.sh`. Os 113 testes host
passaram, incluindo preservação dos detalhes de reprovação e comparação
dos bits BF16. Ver [P35-engine.md](P35-engine.md) para o comando.

## Replay da camada real 0 aprovado em bits

`artifacts/p3/engine-bridge/diagnosis-20261204T203814.767079Z/result.json`
registrou seis despachos concluídos. Original FastFlowLM, IRON padrão e
array misto deram o mesmo x/KV em bits nas duas repetições e contra a CPU.
As saídas foram relidas e seus hashes conferidos; 1.536 elementos de x e
512 de KV mudaram de fato em relação à entrada. Não explica ainda a
reprovação do modelo completo.

O próximo diagnóstico usa um bundle separado `engine-shadow` e buffers
privados para comparar as 35 camadas e os caches compartilhados em até
quatro passos do Trial 1. Caso as camadas sejam exatas, compara seus
resultados com o runlist verdadeiro. A primeira diferença salva suas
entradas/saídas. Os 117 testes host passaram. Comando:
`bash scripts/start-p35-shadow.sh`. Execução nativa pendente; o decode
do modelo permanece Q4NX e a aceitação do motor continua reprovada.

## Diferença localizada em uma fronteira numérica de RMS

`engine-shadow/run-20261204T211421.908484Z` confirmou 135 despachos e
localizou a primeira divergência na camada 9/global, contexto 84,
segundo passo. O primeiro passo completo, incluindo runlist, e as
camadas 0–8 do segundo passo foram exatos. IRON padrão e misto deram
o mesmo resultado; o original coincidiu em bits com a CPU recalculada.
O L2 relativo de x do IRON/misto é 0,012732746, acima de 0,01.

Na simulação CPU, mudar um único elemento da normalização inicial em
um passo BF16 reproduz todo x/KV do IRON. Isso orienta a próxima medição;
não é uma correção aplicada às ativações ou uma tolerância nova.
O teste de RMS isolado e replay da camada com variante experimental
compilou, com 121 testes host aprovados. Executar o comando de RMS em
[P35-engine.md](P35-engine.md). Não há decode IQ2 do modelo aprovado.

## Correção de RMS confirmada na NPU

`rms-boundary/run-20261204T220623.601887Z` confirmou a diferença de
um passo BF16 no elemento 712 e a eliminou com a expressão corrigida,
mantendo o fator RMS. A camada completa corrigida deu x/KV exatos contra
CPU e original nas duas repetições; os controles reproduziram a falha.
As saídas completas foram rechecadas em bits. A decisão está em
`artifacts/p3/rms-boundary/decision.json`.

O próximo bundle é `artifacts/p3/engine-rms`, separado dos anteriores.
`bash scripts/start-p35-rms-engine.sh` reutiliza o baseline concluído
e compara dez gerações de 32 tokens com os critérios numéricos originais.
Os 123 testes host passaram. Correção do motor completo continua pendente;
decode IQ2 do modelo e redução global de RAM não estão demonstrados.

## Motor com RMS corrigido: mesma geração, divergências restantes

`engine-rms/run-20261204T221956.586173Z` completou 341 etapas e dez
gerações, com os mesmos 320 tokens. O desvio máximo de logprob do token
selecionado passou de 0,010400772 para 0,0003261566. Oito pares têm esses
logprobs exatos e oito mantêm os conjuntos top-5, mas só o Trial 5 passou
o critério completo. As probabilidades restantes ainda reprovam o motor.

`scripts/start-p35-rms-shadow.sh` prepara o diagnóstico direto entre
original e versão corrigida, no Trial 6 e quatro passos. A primeira
diferença observada nesse caso já está no quinto token. O bundle é
separado, preserva os anteriores e mantém igualdade em bits. Compilou
e os 125 testes host passaram; despacho pendente. Sem modelo IQ2
completo, economia global de RAM ou comparação válida de velocidade.
