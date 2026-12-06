# Resultado do P2 — decoder vetorial e consumo local

Decisão: **GO para uma projeção isolada no P3**, com GGML66 e a variante
vetorial como base. A correção dos decoders, o ganho de velocidade isolado
e o consumo local de tiles passaram na NPU Krackan via HRX. Integração de
modelo, packing BFP16 e metas de inferência continuam pendentes.

## Evidências combinadas

- `artifacts/p2/npu-20261204T094130.614693Z/result.json`: os 42 casos dos
  decoders passaram bit a bit, incluindo o tensor IQ2 real. As 16
  configurações de benchmark completaram três rodadas de dez medições.
  O status global desse relatório é `failed` porque a etapa seguinte do
  consumidor recebeu os argumentos na ordem errada pelo coletor.
- `artifacts/p2/npu-20261204T101058.089828Z/result.json`: após corrigir a
  ligação dos buffers, os dez casos de streaming passaram, nos dois
  layouts, com `stream_pass`, `hardware_dispatch: true` e runtime HRX.
  A assinatura foi conferida antes e depois das chamadas temporizadas,
  incluindo o reset entre sequências.
- Os hashes de todas as fontes `src/iq2/` coincidem entre essas execuções
  e com os arquivos atuais. A correção afetou somente o coletor Python.
  O hash dos 270.336 bytes da fixture real também coincide nos relatórios
  e com o payload salvo. Portanto os resultados podem ser avaliados em
  conjunto, preservando os estados originais das duas execuções.
- `artifacts/p2/host-reference.json`: 38.010.880 pesos conferidos contra
  a função original GGML, incluindo 1.048.576 pesos reais. Os 53 testes
  do projeto passaram. A decisão estruturada fica em
  `artifacts/p2/p2-decision.json`.

## Decoder isolado

Tensor real: `blk.0.attn_k.weight`, 1024 × 1024, 4.096 blocos IQ2_XXS.
Valores abaixo são medianas das três medianas de rodada. O tempo é o
dispatch completo HRX, incluindo overhead de submissão/completion; não
usa subtração de dispatch vazio nem contador de ciclos on-chip.

| Variante | Layout | Dispatch | Taxa |
| --- | --- | ---: | ---: |
| Escalar P1 | GGML66 | 112,445 ms | 9,325 Mpesos/s |
| Cálculo por grupo | GGML66 | 17,582 ms | 59,640 Mpesos/s |
| Vetorial | GGML66 | 2,963 ms | 353,853 Mpesos/s |
| Vetorial | SoA74 | 2,770 ms | 378,579 Mpesos/s |

A variante vetorial GGML66 foi 37,95× mais rápida que o escalar para esse
tensor na mesma sessão. Não é uma comparação com Q4NX, nem um ganho de
tokens/s do FastFlowLM. Foram três rodadas alternadas em uma sessão,
sem sessões independentes de benchmark ou controle explícito de frequência.

O SoA foi cerca de 7% mais rápido em taxa de processamento que GGML66,
mas ocupa 12,12% mais bytes comprimidos por bloco, antes de custos do
loader/runtime. Para a próxima projeção, escolher GGML66 prioriza manter
os pesos compactos e evita repacking adicional. SoA continua disponível
como alternativa de desempenho; a escolha pode ser revista após medir
uma projeção e a memória total.

## Streaming local

Os dois Workers processaram 4, 12, 256 e 4.096 blocos sintéticos e o tensor
real de 4.096 blocos. Todos os dez casos produziram as assinaturas uint32
esperadas. A saída externa permaneceu em 32 bytes, enquanto a soma dos
buffers declarados ficou em 9.808 bytes para GGML66 e 9.872 para SoA74.
Esses totais incluem FIFOs e reservas de dados dos Workers, mas excluem
stack, código, páginas e buffers de entrada do runtime. O FIFO BF16 local
tem dois tiles de 2 KiB; não existe um intermediário BF16 em DDR nesse
caminho diagnóstico.

No tensor real, dispatch do decoder mais consumidor ficou em 3,756 ms
para GGML66 e 3,741 ms para SoA74. O consumidor acrescenta trabalho de
checksum e usa outro core. Esses tempos vêm de uma execução posterior;
não demonstram vantagem de velocidade de uma projeção fundida.

O caminho de comparação completa do decoder escrevia 2 MiB BF16 para esse
tensor. O caminho diagnóstico usa apenas saída externa de 32 bytes e
reutiliza os tiles locais. A assinatura não é uma codificação sem perdas
nem prova de igualdade de cada elemento por si só: a igualdade completa
foi comprovada nos testes independentes do decoder. O consumo local ainda
precisa ser repetido com a operação útil da projeção.

## Entrada no P3

Substituir o consumidor de diagnóstico por uma projeção, começando pelo
contrato de formato e pela referência numérica. BF16 linear do decoder e
BFP16 dos operadores atuais do FastFlowLM são contratos distintos. Depois
validar uma projeção de prefill e uma de decode, cujos caminhos no engine
são diferentes. O roteiro está em [P3.md](P3.md).

O P2 não demonstra redução de 35% na memória do modelo, retenção de 70%
do decode Q4NX ou qualidade de um modelo IQ2 para coding. Essas metas
continuam associadas à projeção integrada e ao modelo completo.
