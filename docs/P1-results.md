# Resultado do P1 — IQ2_XXS no Krackan

Decisão: **GO condicional para otimização P2**. O decoder isolado funciona
na NPU com saída exata nos casos conferidos. A versão escalar ainda precisa
de otimização; estes dados não demonstram velocidade ou economia de RAM de
um LLM completo.

## Evidências conferidas

- `artifacts/p1/npu-20261204T014247.587193Z/result.json`: `pass`, runtime
  HRX, `hardware_dispatch: true`, `real_fixture_tested: true`. Todos os
  12 casos passaram: seis conjuntos de dados, dois layouts cada. Houve
  comparação exata de uint16 representando bits BF16 e dez chamadas
  temporizadas por caso, com tempo reportado pela NPU.
- `artifacts/p1/host-reference.json`: 20.709.376 pesos sintéticos e 1.024
  reais aprovados. A função C original do GGML, com adaptador FP16 host,
  confere com a referência NumPy e com o mesmo core C++ compilado no host.
  O inverso do repacking recupera os bytes originais.
- `artifacts/p1/real-fixture/provenance.json`: quatro blocos IQ2_XXS do
  tensor `blk.0.attn_k.weight`, shape 1024 × 1024, Qwen3-0.6B. Commit
  Hugging Face `92eb3efb58dec03a7e67bdc8720a1539b2594eb9`, offset absoluto
  163.969.536. Foram transferidos 5.505.024 bytes (5,25 MiB) em ranges de
  um arquivo de 280.496.640 bytes. Não houve download integral.
- SHA-256 dos 264 bytes IQ2 extraídos, recalculado nesta conferência:
  `3b4900f1095587fa66fa3db494dc5fff71bffd08d24b4a9dfbeba0622994c2de`.
  A conferência cobre a amostra; não verifica o hash do GGUF completo.

## Custo observado

Tempos medianos em uma execução sequencial no host. Cada caso tem dez
medições; não houve alternância dos layouts nem várias sessões de benchmark.
O tempo calibrado do SDK usa submit até completion medido no host, menos
a mediana de um dispatch vazio. Não é leitura de contador de ciclos on-chip.

| Caso | Pesos | GGML66 | SoA74 | Taxa GGML / SoA |
| --- | ---: | ---: | ---: | ---: |
| Tile real | 1.024 | 128,28 µs | 126,63 µs | 7,98 / 8,09 Mpesos/s |
| Streaming sintético | 65.536 | 6,768 ms | 6,767 ms | 9,684 / 9,685 Mpesos/s |
| Cobertura índices × sinais × subescalas | 4.194.304 | 424,739 ms | 424,439 ms | 9,875 / 9,882 Mpesos/s |

Mpesos/s foi calculado por `blocos × 256 / latência_em_µs`. O campo genérico
`Throughput` do harness não deve ser interpretado como taxa de tokens nem
como FLOPS de uma projeção. A latência inclui execução/transferências do
operador isolado; não separa custo do lookup, aritmética e DMA.

No maior caso, o SoA reduziu a mediana em 0,071%, usando 12,12% mais bytes
comprimidos (74 em vez de 66 por bloco). A diferença não justifica escolher
SoA como padrão com estes dados. Manter GGML66 como referência compacta e
SoA como candidato experimental. A amostra real tem só um tile, portanto
não fornece uma medida representativa de throughput de pesos reais.

O kernel usa um core e quatro blocos por tile. Os FIFOs em profundidade dois
têm 4.624/4.688 bytes de payload, independentes do número total de blocos.
As LUTs e reservas constam em P1.md e nos artefatos do compilador. O teste
materializa toda a saída BF16 em um buffer externo: o maior caso escreve
8 MiB expandidos. Isso atende à prova isolada, mas o objetivo de memória
exige consumir e reutilizar tiles localmente.

## Condição para avançar

O caminho IQ2_XXS → BF16 foi comprovado no hardware para os casos testados.
A hipótese a testar agora é reduzir o custo escalar por peso, com operações
vetoriais e lookup apropriado ao AIE2P. É preciso medir controles de DMA e
repetir a comparação dos layouts na mesma carga antes de atribuir um ganho
a qualquer componente.

O P2 precisa preservar os resultados exatos e demonstrar saída consumida
localmente com buffer de tamanho fixo. Depois será possível integrar uma
projeção, incluindo o contrato BFP16 do FastFlowLM. A API de loader IQ2, o
decode fundido, memória total, qualidade e metas de tokens/s seguem abertos.
O resultado escalar atual não aprova as metas de 35% de economia ou 70%
do decode Q4NX.
