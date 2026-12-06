# P0 — resultado e decisão

Status: **GO para a PoC isolada de IQ2 (P1)**.

Evidência principal:
`artifacts/p0/gemma-compare-20261204T003054.138783Z/comparison.json`.
O relatório registra `integration_evidence=pass` e
`numerical_assessment=within_observed_stock_repeat`.

## Comparação Gemma E2B

Foram dez pares, mesmos pesos, mesmos payloads, contexto efetivo 2048,
83 tokens de entrada e 128 gerados. As bibliotecas foram conferidas nos
mapeamentos dos processos. Dequantização e projeção Q IRON retornaram
estado completed (4) durante a execução do modelo na NPU.

Nos dez pares, texto, raciocínio, tokens e conjuntos de candidatos top 5
coincidiram. A diferença máxima dos logprobs escolhidos e do top 5 foi
zero; o controle de repetição original também deu zero. Foram 1.280 tokens
de saída comparados por braço, além de warmups/controle. Isso não verifica
todos os logits, prompts, shapes ou arquiteturas.

| Mediana | Original | IRON |
| --- | --- | --- |
| TTFT cliente | 731,32 ms | 658,35 ms |
| Prefill | 114,44 tok/s | 127,27 tok/s |
| Decode | 27,30 tok/s | 27,45 tok/s |
| Pico amostrado PSS | 6,2185 GiB | 6,2220 GiB |

Nesta carga, prefill +11,22% e TTFT -9,98%; decode praticamente igual.
São medições sequenciais de um prompt curto, não uma garantia geral de
ganho. O override cobre prefill; decode mantém os overlays originais.
O uso de memória é essencialmente igual: IQ2 ainda não está implementado.

Não foi observado swap nas páginas do servidor monitoradas nem swap-in
global. Houve 1.559 e 2.710 páginas de swap-out global (6,09 e 10,59 MiB
em páginas de 4 KiB), respectivamente. Esses contadores podem incluir
outros aplicativos; não representam ausência total de atividade de swap.

## Complemento do mapa de fontes

Os caminhos abaixo são relativos aos fontes Gemma do SDK, salvo indicação.

| Arquivo:símbolo | Contrato confirmado |
| --- | --- |
| `src/include/tensor_utils/q4_npu_eXpress.hpp::Q4NX` | Herda SafeTensors, declara convert_model, reorder e dequant. Implementação em libq4_npu_eXpress.so; o checkout auditado publica header e binários, não a implementação do converter. Nenhum loader GGUF/IQ2 foi encontrado aqui. |
| `src/detail/gemma4e_npu/gemma4e_npu_def.hpp::gemma4e_desc::load_layer_weights` | Lê tensores por descritores e faz reorder para offsets no BO quantizado. Up/gate são intercalados em fatias; tipo, tamanho e alinhamento fazem parte do contrato. |
| `src/detail/gemma4e_npu/gemma4e_npu.cpp::Impl::load_weights` | Carrega embeddings, norm, projeções por camada e head, sincronizando BOs. Hooks layer_weights_loaded e head_weights_loaded existem, mas não são substituídos neste experimento. |
| `gemma4e_npu.cpp::Impl::set_context_length` | Gera sequências de decode e runlist para global/swa e variantes skip, usando proj_weights por camada. |
| `gemma4e_npu.cpp::Impl::forward` | Executa runlist de camadas fundidas, espera conclusão e executa LM head. Não usa o ProjectionGEMM do exemplo de prefill. |
| `gemma4e_npu.cpp::Impl::_prefill_with_mm` | Prepara geometria e buffers e chama os blocos de prefill; caminho validado pelos hooks de dequant/GEMM. |
| IRON `iron/common/declare/operator.py::Operator.design_key` | Identidade de build inclui declaração e nomes de valores vinculados. Não equivale ao futuro manifesto de pesos. |
| iron-tools `aie/utils/compile/__init__.py::NPU_CACHE_HOME` | Cache compilado isolado em artifacts/npu-cache. O cache de peso/layout experimental ainda não existe. |

## Decisão e limites

O gate de ambiente, baseline e integração passou para P1. Foram fixadas as
versões, executados testes de hardware e operadores, reproduzido o override
no modelo e identificados os contratos de memória e as lacunas.

Para P1 não é necessário alterar o converter binário: a prova começa com
blocos IQ2 e um operador isolado. A integração de arquivos GGUF em P3/P4
exigirá carregamento explícito de buffers compactos e tratamento do decode
fundido. A troca de operadores atual ainda escreve um intermediário
expandido em memória externa. Não há suporte IQ2 nem economia IQ2 provados.

O próximo trabalho está em [P1.md](P1.md): referência host, fixtures,
repacking reversível e, depois, primeiro desquantizador IQ2_XXS na NPU.
