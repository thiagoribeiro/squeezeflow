# squeezeflow: GGUF de 2 bits na NPU AMD XDNA2

> **English summary.** An experiment that runs the `Gemma-4-E2B-it-IQ2_XXS.gguf`
> model on the AMD XDNA2 NPU (Ryzen AI, "Krackan") inside
> [FastFlowLM](https://github.com/FastFlowLM/FastFlowLM). The GGUF weights stay
> compressed in RAM and are decoded on the NPU with no loss: the GGUF blocks
> are transcoded bit for bit, and every stage is checked against llama.cpp on
> the same file.
>
> | | This project (NPU) | llama.cpp (CPU) |
> |---|---|---|
> | Prompt processing | 141 tok/s | 80–93 tok/s |
> | Generation, new text | 32–33 tok/s | ~26 tok/s |
> | Generation, code reusing the prompt | 39–54 tok/s | ~26 tok/s |
>
> Peak memory is 1.8 GiB, against 5.8 GiB for stock FastFlowLM with its Q4NX
> checkpoint, which is a different quantization. The project currently
> supports this one model on NPU2 only. Documentation is in Portuguese.
>
> **Project page:** https://thiagoribeiro.github.io/squeezeflow/

## O que é

O [FastFlowLM](https://github.com/FastFlowLM/FastFlowLM) roda LLMs na NPU dos
Ryzen AI, mas só com os próprios checkpoints Q4NX. Este projeto faz o FastFlowLM
rodar um **GGUF quantizado em 2 bits** (IQ2_XXS, com tensores Q2_K/Q4_K/Q5_K)
com três propriedades:

- **Os pesos ficam comprimidos na RAM.** A NPU decodifica cada bloco na hora
  de usar, e não existe cópia expandida dos pesos.
- **Não há perda de precisão no caminho.** Os blocos GGUF são transcodificados
  **sem perda** para um formato que a NPU decodifica bem. Os resultados são
  comparados com o llama.cpp no mesmo arquivo GGUF.
- **É mais rápido que a CPU.** A comparação é com o llama.cpp na mesma
  máquina.

Hardware testado: Ryzen AI 5 330 (NPU2 "Krackan", XDNA2), 16 GiB de RAM, Linux.

## Resultados

Mesmo GGUF (`san27079/Gemma-4-E2B-it-GGUF`, `Gemma-4-E2B-it-IQ2_XXS.gguf`),
mesma máquina e decodificação greedy:

| | Este projeto (NPU + CPU) | llama.cpp CPU (`b9fcf77`) |
|---|---|---|
| Prefill (processar o prompt) | **141–143 tok/s** | 80–93 tok/s |
| Decode, texto novo | **32–33 tok/s** | ~26 tok/s |
| Decode, editar código do prompt | **39 tok/s** | ~26 tok/s |
| Decode, copiar código do prompt | **54 tok/s** (~2x) | ~26 tok/s |
| Memória (PSS pico do servidor) | 1,8 GiB | — |

**Precisão.** O llama.cpp roda em *teacher forcing*: em cada posição ele vê o
mesmo prefixo que a NPU viu.

- O token da NPU é o argmax do llama.cpp em **89–100%** das posições,
  conforme o prompt.
- Nas posições que divergem, a margem da referência é pequena.
- Nenhum token da NPU ficou fora do top-10 da referência.
- Cada otimização foi aceita só se não piorasse essa concordância.

**Qualidade do modelo.** O modelo é pequeno (E2B) e está em 2 bits. Ele erra
e repete, e o llama.cpp faz o mesmo com o mesmo arquivo. O foco aqui é o
motor, não o modelo.

## Como funciona

1. **IQ2P: transcodificação sem perda.**
   - Cada bloco GGUF (IQ2_XXS, Q2_K, Q4_K) é reescrito num layout de planos
     de bits que o core AIE decodifica com poucas instruções vetoriais.
   - O resultado de cada peso é o mesmo, bit a bit.
   - Fonte: `src/flm_iq2/compact.py` e `iq2p.h`.
2. **Decode pela camada fundida do FastFlowLM.**
   - O kernel de projeção da camada de decode da AMD foi trocado por um que
     lê blocos IQ2P.
   - Uma chamada à NPU por camada, e as 35 camadas vão numa única lista de
     execução.
   - A head (Q5_K, 262 mil linhas) roda na CPU em AVX-512 BF16, exata.
3. **Prefill híbrido NPU + CPU.**
   - O prompt passa em blocos de 16 tokens. Na NPU, cada bloco de pesos é
     decodificado uma vez e multiplicado por vários tokens. Para cada token,
     o resultado é idêntico bit a bit ao do kernel de decode.
   - Normas, RoPE, K/V, atenção com softmax exato e o caminho por camada
     rodam na CPU em fp32, em paralelo com a NPU.
   - O GEMM de prefill da AMD foi descartado porque arredonda para bfp16 e
     perde precisão.
4. **Decode especulativo por *prompt lookup*.**
   - Quando o texto gerado repete um trecho do prompt ou da própria saída, o
     engine propõe a continuação e confere até 16 tokens numa passada.
   - Os tokens confirmados saem sem passar pelas camadas.
   - Um portão desliga a especulação quando ela não compensa, e por isso o
     texto novo não fica mais lento.

## Estrutura

| Caminho | Conteúdo |
|---|---|
| `src/flm_iq2/` | Formato IQ2P, kernels AIE (decode e prefill de M tokens) e geração do engine |
| `src/compat/` | Overrides C++ injetados no build do engine Gemma 4 do FastFlowLM (`p7_overrides.hpp`, `p8_overrides.hpp`) |
| `src/iq2/` | Fases anteriores: operadores IRON, oráculos GGML e referências de host |
| `scripts/` | Builds (`build-pN-*.py`), execuções na NPU (`pN_*_run.py`), entradas (`start-*.sh`) |
| `tests/` | Testes de host (não precisam da NPU) |
| `docs/` | Planos e resultados de cada fase, com números e limites |

## Requisitos e reprodução

- **Hardware:** NPU XDNA2 (testado só no Ryzen AI 5 330 "Krackan") com o driver
  `amdxdna` e acesso a `/dev/accel/accel0`.
- **Software:** Linux, Python 3.14, GCC, CMake e Ninja.
  - O `fastflow-sdk==0.1.0` é instalado por `scripts/bootstrap-sdk.sh` num
    `.venv` local.
  - As versões estão fixadas em `toolchain-lock.json`.
- **Pesos:** baixados do Hugging Face no commit fixado pelos scripts de
  preparação (`scripts/p4_index_model.py`, `scripts/p4_prepare_model.py`).

A reprodução completa ainda segue a cadeia de fases do projeto:

1. baseline P0;
2. controle P4 (`scripts/build-p4-full.py`);
3. P7.1 (`scripts/build-p7-engine.py`);
4. P8 (`scripts/build-p8-engine.py`).

Cada build confere os anteriores por hash. **Ainda não há um script único de
instalação**; esse é um próximo passo. Depois dos builds:

```bash
bash scripts/start-p8.sh --prompt "Write a Python function that reverses a list."
bash scripts/start-p8.sh --no-spec ...         # sem especulação, para comparar
.venv/bin/python -m unittest discover -s tests # testes de host
```

Os artefatos (builds, modelos, evidências `run-*/result.json`) ficam em
`artifacts/`, fora do repositório. Os docs citam esses caminhos como
evidência local.

## Documentação

- [P7: decode pela camada fundida da NPU](docs/P7-results.md)
- [P8: plano (ideias avaliadas e medições)](docs/P8-PLANO.md)
- [P8: prefill híbrido e decode especulativo](docs/P8-results.md)
- [P4.2: referência llama.cpp no mesmo GGUF](docs/P4.2-results.md)
- [P4.3: RAM e velocidade pareadas](docs/P4.3-results.md)
- [Estado consolidado (05/12/2026)](docs/ESTADO-ATUAL-2026-12-05.md)
- [Histórico completo das fases P0–P7](docs/HISTORICO.md)

## Limites

- **Só um modelo:** Gemma-4 E2B, e só a NPU2. A camada fundida é específica
  dessa arquitetura.
- **A especulação depende do texto.** Ela ajuda quando a resposta reaproveita
  o prompt e fica neutra em texto novo.
- **A head na CPU** (~8 ms por token) é hoje a maior parte do tempo quando a
  especulação acerta.
- **É um experimento,** não um produto. Não há suporte a imagens ou áudio, só
  a texto.

## Licença

MIT (ver `LICENSE`). Partes derivadas do SDK da AMD (Apache-2.0 WITH
LLVM-exception / MIT) e do GGML (MIT) estão listadas em `NOTICE`. Os binários
NPU do FastFlowLM (xclbin, bibliotecas) têm licença própria da AMD e **não**
fazem parte deste repositório.
