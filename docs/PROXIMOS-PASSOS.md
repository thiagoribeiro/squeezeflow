# Próximos passos após o modelo GGUF completo

Documento de trabalho de 05/12/2026. Complementa o
[estado consolidado](ESTADO-ATUAL-2026-12-05.md) e o [plano](PLAN.md).
Cada etapa traz objetivo, o que reutilizar, aceite e evidência esperada.
Nada aqui é resultado: são contratos a cumprir. Scripts marcados como
"a criar" ainda não existem.

## Ponto de partida

A rota aprovada é a do run
`artifacts/p4/full-model/run-20261205T190753.621602Z/`, consolidada em
[decision.json](../artifacts/p4/full-model/decision.json): oito tokens,
35 camadas por travessia, PSS amostrado de 1,48 GiB e 0,10 tok/s.

O bundle `artifacts/p4/full-model/bundle/` (biblioteca com SHA256
`5c830a286bb7…`) é o **controle funcional** das próximas etapas e não deve
ser sobrescrito. Novos builds ficam em diretórios próprios, por exemplo
`artifacts/p4/gemv-decode/`.

## O que o código atual faz para gerar um token

Conferido nos fontes, não apenas nos relatórios:

- `forward(int ids)` é reescrito em `src/iq2/full_engine.py` para chamar
  `prefill({ids})`. O token novo percorre o caminho do prefill.
- Cada projeção passa por `p4full::matrix()` em
  `src/compat/p4_full_overrides.hpp`:
  1. zera e preenche a entrada `A` com M arredondado para **512 linhas**;
  2. `load_matrix()` descompacta a matriz na NPU em lotes de 4.096 blocos,
     com uma sincronização host↔device por lote;
  3. cada bloco de 256 valores é reorganizado **na CPU** (`place`, cópia de
     512 bytes) para o layout do GEMM;
  4. executa o GEMM BF16 M=512 do SDK.
- A head faz 32 tiles de 8.192 linhas por token. Assim relê a tabela
  `token_embd.weight` Q5_K inteira, 262.144 × 1.056 bytes = **276.824.064
  bytes por token**, e executa 32 GEMMs M=512.
- O `server.log` tem só marcadores e contadores, sem tempos. O
  `result.json` registra contagens (2.475 projeções, 17.840 lotes de
  descompactação), não tempos. **Não existe perfil**, e não dá para montar
  um a partir do run aprovado.

## P4.0 — Perfil da rota atual

Objetivo: saber onde está o tempo antes de mudar o decode.

- Acrescentar medições `std::chrono::steady_clock` por categoria em
  `p4_full_overrides.hpp`:
  - lotes de descompactação (dispatch e sincronização);
  - reorganização `place` na CPU;
  - GEMM;
  - head;
  - restante do prefill (atenção, normas, KV).
- Emitir os totais por travessia no log e agregá-los por token em
  `scripts/p4_full_run.py`.
- Gerar em um diretório novo, preservando o bundle de controle.

| Aceite | Evidência |
| --- | --- |
| Tokens iguais aos do run aprovado com o mesmo prompt; soma das categorias coerente com o TTFT/decode reportado | `run-*/result.json` com tabela de tempo por categoria |

Execução pelo usuário: `bash scripts/start-p4-full.sh`, ou um modo de
perfil equivalente (a criar). O resultado define as prioridades do P4.1 e
do P6; nenhum percentual deve ser presumido antes disso.

## P4.1 — GEMV fundido para um token, em todos os formatos

> **Status (2026-12-05): integrado.** Decode a 3,59 tok/s, PSS 1,63 GiB e
> resposta curta igual à do controle. Respostas longas entram em repetição,
> também na rota toda em NPU. Detalhes e limites em
> [P4.1-results.md](P4.1-results.md).
>
> **Atualização:** P4.2 ([resultados](P4.2-results.md)): a repetição vem do
> IQ2_XXS, e o llama.cpp na CPU também degenera. P4.3
> ([resultados](P4.3-results.md)): PSS 1,65 GiB contra 5,77 GiB (+0,68 de
> swap) do Q4NX. P4.4 ([resultados](P4.4-results.md)): o servidor sobe sem
> pesos Q4NX. P6 em andamento ([resultados](P6-results.md)): 4,86 tok/s.

Objetivo: trocar descompactação → reorganização → GEMM M=512 por um GEMV
que descompacta e multiplica no próprio core, sem expandir a matriz em DDR.

Integração com o menor risco: dentro de `matrix()`, quando
`effective == 1` (token novo), chamar o GEMV. Atenção, KV, RoPE, normas e
as escalas dos embeddings (`sqrt(1536)` e `16`) continuam na rota atual.
Reescrever o decode fundido original do SDK fica para depois.

O que já existe e o que falta:

| Peça | Situação |
| --- | --- |
| `IQ2GEMV` em `src/iq2/gemv_operator.py` e `gemv_tile.cc` | Fundido, oito cores, K%256 e N%64; variante `unrolled66` escolhida em `artifacts/p3/decode/fast-decision.json` |
| Taps em `src/iq2/gemv.py` | Aceitam só registros IQ2 de 66/68 bytes |
| Decoders Q2_K (84 B), Q4_K (144 B), Q5_K (176 B) | Em `src/iq2/gguf_decode.cc`, usados hoje só no decoder em lotes |
| `per_layer_model_proj.weight` BF16 (1536 × 8960) | Sem consumidor GEMV; o controle `mv` BF16 expandido do `IQ2GEMV` é um ponto de partida |
| Oráculos GGML | `src/iq2/gguf_reference.py` |
| Carregamento no motor | Padrão `register_xclbin` + `load_sequence` + BO fixo, como `initialize()` faz com `gguf_decode` |

Subetapas:

1. Referências host de GEMV para Q2_K, Q4_K, Q5_K e BF16 contra os oráculos.
2. Generalizar taps e registros do `IQ2GEMV`, ou criar um operador por
   formato. Executar isolado na NPU com os shapes reais de
   `artifacts/p4/full-model/matrix-selftest.json`.
3. Head Q5_K por GEMV, mantendo tiles limitados.
4. Ligar ao motor e repetir os self-tests nativos antes da geração.

| Aceite | Evidência |
| --- | --- |
| Cada formato com bits BF16 iguais ao controle (os dois zeros equivalentes); tokens iguais aos da rota P4 com o mesmo prompt, seed e GGUF; tok/s medido, sem meta mínima | `artifacts/p4/gemv-decode/run-*/result.json` e `decision.json` |

Execução pelo usuário: `bash scripts/start-p4-gemv.sh` (a criar).

## P4.2 — Resposta completa e referência na CPU

Objetivo: gerar uma resposta inteira (uma função Python curta) e conferir
contra uma execução independente do **mesmo GGUF**.

- Não há llama.cpp instalado na máquina, e `artifacts/upstream-sources/`
  guarda só trechos auditados. O commit fixado `b9fcf77a…` já contém
  `src/models/gemma4.cpp`.
- Proposta: checkout desse commit em `upstream/` (fora do Git) e build de
  CPU. Isso exige download e compilação, com autorização do usuário.
- Execução greedy, mesmo prompt e contexto; gerar até o EOS.
- Comparar tokens e logprobs posição a posição e registrar as divergências.
  As diferenças de arredondamento (BF16 na NPU contra FP32 na CPU) devem
  ser explicadas, sem tolerância ampla para aprovar.
- Não comparar contra o checkpoint Q4NX: é outra quantização, como já
  decidido no estado consolidado.

## P4.3 — RAM e velocidade pareadas

Objetivo: a primeira porcentagem de economia de RAM do modelo GGUF completo.

- Mesmo prompt, contexto 2k e comprimento de saída; warmup e dez medições
  por braço.
- Braços: baseline Q4NX, embeddings Q5_K e GGUF completo com GEMV.
- O amostrador em `scripts/p0_baseline.py` lê só `Rss`, `Pss` e `Swap` de
  `smaps_rollup`. Acrescentar `Pss_Anon` e `Pss_File`: com mmap, as páginas
  do GGUF entram no PSS e podem crescer com o contexto e os tokens usados.

| Aceite | Evidência |
| --- | --- |
| Tabela pareada com pico de PSS (anônimo e de arquivo), swap, TTFT e decode por braço | `artifacts/p4/paired/decision.json` (a criar) |

## P4.4 — Desacoplar do checkpoint Q4NX

O motor ainda recebe o objeto `Q4NX&` em `load_weights` (reescrito em
`full_engine.py`), e `p4compact::Embedding::init_weights(Q4NX&, key)` em
`src/compat/p4_embedding.hpp` também o aceita. O frontend abre o header e o
catálogo por exigência da API do SDK.

- Auditar o que ainda é lido do Q4NX e do catálogo/config.
- Aceite: o servidor sobe e gera sem o arquivo de pesos Q4NX. Tokenizer e
  config podem continuar vindo do catálogo nesta etapa.

## P5 — IQ3 e outras variantes

Somente depois do P4.1 a P4.4. Fixar um GGUF IQ3_S ou IQ2_XS por commit,
inventariar com `scripts/p4_index_model.py`, acrescentar decoder e oráculo
GGML e repetir os mesmos gates (host, NPU isolada, motor). MoE fica depois.

## P6 — Otimização

Prioridades definidas pelo perfil do P4.0. Candidatos já visíveis no código:

- leitura dos 276,8 MB da tabela Q5_K pela head em cada token;
- workspace expandido de 36 MiB e reorganização na CPU no prefill;
- uma sincronização host↔device por lote de 4.096 blocos.

As metas de 20 tok/s e de 70% do decode Q4NX valem para esta fase e não
bloqueiam as anteriores.

## Regras de trabalho

- O ambiente do agente não acessa `/dev/accel/accel0`. Agrupar compilação
  e testes host (`.venv/bin/python -m unittest discover -s tests -v`)
  antes de pedir uma execução na NPU ao usuário.
- Em falha, gravar entrada, pesos e saídas em `run-*/diagnostic/`. Não
  afrouxar tolerâncias para aprovar.
- Não declarar suporte, economia de RAM ou ganho de velocidade sem medição.
  Compilar sozinho é `compile_pass`.
