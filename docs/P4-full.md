# P4 — primeira rota de modelo GGUF completo

O próximo teste passa a usar todos os pesos do modelo de texto Gemma E2B
do GGUF fixado, incluindo as projeções, o caminho por camada e a head.
A extensão passou no smoke test nativo de texto: duas requisições com
quatro tokens cada e oito travessias completas das 35 camadas. Qualidade
de respostas úteis e velocidade prática ainda estão pendentes.

```bash
bash scripts/start-p4-full.sh
```

O comando não baixa modelos nem recompila a toolchain. Primeiro verifica
hashes da biblioteca, fontes, assets e GGUF; depois inicia seu próprio
servidor, executa duas requisições curtas e encerra esse servidor. O teste
tem warmup e uma requisição medida de até quatro tokens cada. Para pedir
mais texto depois, existe `--tokens 16`.

## Implementação

- O mmap compartilhado preserva IQ2_XXS, Q2_K, Q4_K, Q5_K, BF16 e F32.
  Os embeddings continuam usando a integração Q5_K já aprovada.
- Um único decoder NPU processa os quatro formatos quantizados de matrizes,
  em batches de 4.096 blocos e oito cores. A referência host foi comparada
  com as funções originais GGML e amostras dos 317 tensores quantizados.
- Uma matriz por vez é descompactada na NPU e organizada no layout BF16
  que o GEMM já fornecido pelo SDK consome. O workspace de pesos tem 36 MiB;
  ativações, saída e transporte somam aproximadamente outros 26,7 MiB.
  Isso é uma expansão temporária por projeção, não fusão local completa.
- As antigas alocações persistentes de projeções Q4NX, PLI e head são
  substituídas por placeholders pequenos, sem valores de pesos Q4NX.
  As cinco expansões antigas de prefill também deixam de reservar suas
  matrizes completas. O novo caminho usa o workspace compartilhado.
- A head lê a tabela Q5_K em tiles de 8.192 linhas. Não expande a matriz
  inteira do vocabulário. A escala dos embeddings não é aplicada na head.
- Atenção, máscaras causais, RoPE, KV cache, residual e normalizações
  reaproveitam o prefill do SDK. A primeira implementação de decode usa
  esse mesmo caminho com uma entrada de um token. Pode ser lenta; otimizar
  o decode fica depois da validação funcional.

Os dados de normas e escala das camadas também vêm do GGUF. O frontend
ainda usa o catálogo/config e abre o header Q4NX existente por exigência
da API do SDK. O método que carregava valores Q4NX foi substituído; ele
carrega as normas GGUF e inicializa o novo caminho. Essa dependência de
catálogo/header é uma limitação de empacotamento a remover posteriormente.
Esta versão experimental aceita texto; imagens e áudio são rejeitados.

## Validação automática dentro do teste

Antes de gerar texto, o motor executa na NPU o decoder sobre um batch com
amostras dos quatro formatos e compara os bits BF16 com a referência.
Em seguida, executa onze multiplicações com entradas de base nos tamanhos
reais das projeções, conferindo IQ2, Q2_K, Q4_K, Q5_K e BF16 contra GGML.
Essas entradas selecionam duas colunas diferentes das matrizes, verificando
o layout do GEMM e a passagem entre blocos K256. Valores BF16 não nulos
devem coincidir bit a bit; os dois sinais de zero são equivalentes na soma.

Na primeira execução nativa (`run-20261205T185305.423141Z`), o decoder
completo passou e a primeira multiplicação IQ2 falhou. O resultado original
permanece reprovado. A revisão seguinte seleciona o GEMM BF16 de maior
precisão do SDK e usa os tamanhos reais das matrizes, em vez de N64. A
organização dos pesos foi conferida byte a byte contra todo o tensor
BF16 `model.per_layer_model_proj.weight_prefill` do checkpoint SDK.
Isso ainda não confirma a causa da divergência anterior: a saída daquele
teste não foi capturada. A revisão passou na NPU na execução abaixo.

Se houver nova divergência, o motor grava entrada, pesos, saída esperada,
saída calculada e primeiro índice diferente em `run-*/diagnostic/`. O
teste mantém a exigência de correção antes de tentar a geração.

O coletor exige a biblioteca correta mapeada, os dois self-tests aprovados,
travessias completas das 35 camadas para cada logit gerado e uso do caminho
de um token após prefill. Registra saída, logprobs, RSS/PSS/swap e progresso
por camada. A aceitação desse smoke test não aprova qualidade ou velocidade.

Assets, fontes copiadas e biblioteca ficam em `artifacts/p4/full-model/`.
O build e o teste preservam os bundles anteriores, inclusive o experimento
de embeddings que demonstrou a redução de RAM. A evidência de execução
ficará em `artifacts/p4/full-model/run-*/result.json`.

Para recompilar a extensão a partir do GGUF local verificado:

```bash
.venv/bin/python scripts/build-p4-full.py
```

## Resultado nativo de 05/12

Execução: `artifacts/p4/full-model/run-20261205T190753.621602Z/result.json`.
Decisão: `artifacts/p4/full-model/decision.json`.

Passaram o decoder misto, as onze multiplicações de base nos tamanhos
reais e oito travessias das 35 camadas. Foram 2.475 chamadas de projeção
NPU e 17.840 batches de descompactação, incluindo os self-tests. Biblioteca,
assets, fontes e artefatos anteriores foram conferidos pelos hashes.

| Medição deste smoke test | Resultado |
| --- | ---: |
| Tokens gerados | 8, quatro por requisição |
| Pico de PSS amostrado | 1.556.345 KiB, 1,48 GiB |
| Pico de swap do processo | 0 |
| TTFT da requisição medida | 13,21 s |
| Decode reportado pelo FLM | 0,101 tok/s |

As duas saídas contêm apenas a abertura de um bloco Python e `def`.
Isso prova execução completa de prefill/decode, mas ainda não uma resposta
correta ou útil. A RAM foi medida numa geração curta com amostragem de
um segundo; não foi feita uma comparação pareada do GGUF completo com o
baseline anterior, cujo prompt e comprimento de geração eram diferentes.

O primeiro caminho funcional foi aprovado nesse escopo. Ele ainda repete
descompactação e GEMMs com padding de 512 linhas para gerar um token.
O próximo trabalho é trocar esse decode por consumidores GEMV dos mesmos
pesos compactos e validar uma resposta curta completa contra o mesmo GGUF.
