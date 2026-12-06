# P3.5 — Q IQ2 dentro de uma camada fundida

O M=1 isolado, unrolled66 e a camada SWA E2B inteira passaram na NPU.
`artifacts/p3/layer/fused-20261204T170845.975682Z/result.json` aprovou
20 checagens em contextos 37/511/512/700. K/V permaneceu igual em bits
e Q restaurada repetiu a saída. As capturas foram reconferidas na CPU
em `artifacts/p3/layer/layer-decision.json`.

O próximo teste é a ligação ao motor em modo Q4NX passthrough, já
compilada: `bash scripts/start-p35-engine.sh`. Isso valida os quatro
geradores e captura entradas reais antes de ativar IQ2 no modelo.
Detalhes em [P35-engine.md](P35-engine.md).

## Repetir a camada isolada

```bash
bash scripts/start-p3-layer.sh
```

Reutiliza a Q IQ2 Gemma já extraída. Os outros pesos e entradas da camada
são sintéticos, gerados pelo teste oficial do SDK, com marcadores na
atenção para detectar leituras erradas do cache. Não inicia o servidor
FastFlowLM nem altera o modelo instalado. Alvo: SWA sem skip, D1536,
Q2048, K/V256, M=1.

O resultado esperado é `isolated_fused_IQ2_Q_layer_pass`, com despacho
confirmado, em `artifacts/p3/layer/fused-*/result.json`. `compile_pass`
não aprova a execução. Para compilar sem hardware:

```bash
bash scripts/start-p3-layer.sh --compile-only
```

## Quadros e fluxo

São mantidos os cinco buffers: x, proj, rms, rope_rms e kv. O runtime e
os estágios RMS/RoPE/atenção/MLP/entrada por camada são os do DecodeLayer
fixado. A substituição está no kernel de projeção e em seu scratch.
Os consumidores, store e montagem dos pacotes são reutilizados do SDK.

Um quadro mantém os 5.120 bytes do transporte Q4NX 32×256. Para Q IQ2:

- Cabeçalho de 32 bytes: magic, versão, IQ2_XXS, shape 32×256, coluna K
  e total de seis colunas.
- 2.112 bytes IQ2 originais, 32×66, sem mudar seus valores.
- 2.976 bytes zero de padding de transporte.

O magic começa com padrões BF16 NaN, impossíveis como escalas Q4NX
finitas válidas. O preparador valida todos os cabeçalhos/paddings e a
recuperação exata dos bytes IQ2. O kernel reconhece o cabeçalho e valida
seus campos; os demais quadros usam Q4NX. Somente Q é substituída.

As bandas adjacentes de 32 saídas intercalam as colunas K nos pares de
consumidores. O teste host reconstrói `move_weights` para as 64 bandas
e seis colunas, conferindo cada payload contra as linhas originais.
O layout n8 isolado não é usado diretamente como layout da camada.

## Cálculo e scratch

Cada quadro IQ2 é consumido em quatro grupos n8/K256 pelo unrolled66 e
pelo MAC BF16/RNE com 64 parciais FP32 já aprovado. Por unidade:

- 768 bytes das somas de grupos originais Q4NX.
- 8.192 bytes de parciais FP32 para 32 saídas IQ2.
- 4.096 bytes de pesos BF16 locais e 64 de saída temporária.

Total: 13.120 bytes de scratch. Na última coluna, Q BF16 é convertida
exatamente para FP32 no acumulador. O store SDK volta a BF16 sem mudar
os bits; o pacote segue aos consumidores de head norm/RoPE e atenção.

Q e K/V compartilham somas das ativações em grupos de 32. A primeira
rodada de Q precisa preenchê-las mesmo sendo IQ2, pois K/V Q4NX as usa
depois. O kernel calcula essas somas antes de selecionar o formato.
O teste exige K/V inteiro igual em bits ao original quando só Q muda.

## Aceitação

Para contextos 37, 511, 512 e 700, cobrindo início e wrap da janela:

1. Executar a camada oficial com pesos sintéticos Q4NX.
2. Executar o kernel misto sem IQ2: x e KV devem ser idênticos em bits
   ao SDK, validando o passthrough Q4NX.
3. Trocar somente Q pelo Gemma IQ2: comparar a camada inteira à referência
   CPU híbrida e exigir K/V igual em bits ao original.
4. Zerar escalas IQ2 de Q: x precisa mudar e K/V permanecer igual.
5. Restaurar Q: x e KV devem repetir os bits anteriores.

A referência clona o ambiente da função CPU oficial, trocando apenas o
parse/produto de Q IQ2. O módulo instalado não é modificado. Os demais
cálculos continuam nas funções oficiais. Os marcadores da atenção são
replantados usando a consulta IQ2, mantendo a sensibilidade a erros de cache.

Os limites vêm do [teste oficial fixado](https://github.com/amd/IRON/blob/b7e8ea91eaad163c01fbc93e9253eb66163d4fce/iron/operators/flm/layer/test.py):
L2 relativo de x até 0,01, de K/V novos até 0,002 e igualdade em bits em
x fora da saída e nas demais linhas de KV. O arquivo foi preservado em
`artifacts/upstream-sources/IRON/iron/operators/flm/layer/test.py`, com
blob Git `120d6779f1fb59e565dbc86b5c46414cd3d039b7` conferido pelo teste.
Os limites não foram ampliados. Passthrough, K/V entre formatos e
restauração exigem ainda igualdade em bits, sem usar a tolerância para
absorver diferenças.

## Evidências e limites

`artifacts/p3/layer/host-reference.json` registra o teste CPU: quadro
reversível, x sensível à Q real/zero e K/V inalterado. Não é execução NPU.

O run nativo posterior aprovou todos os critérios. Com IQ2 real, o maior
erro L2 relativo de x foi 0,004049, abaixo do limite 0,01; K/V coincidiu
com a referência. Passthrough e restauração repetiram os bits. As capturas
dos quatro contextos foram conferidas novamente pela CPU na consolidação.
Isso aprova a camada isolada com os demais pesos sintéticos, sem aprovar
o servidor ou ganho de memória.

`artifacts/p3/layer/fused-20261204T170003.753212Z/result.json` tem
`compile_pass`, `hardware_dispatch: false`. SDK e misto compilaram com
27 cores na configuração. Há 16 unidades de projeção e, no misto, 64 call
sites estáticos (quatro estágios por unidade) e 16 scratch buffers de
13.120 bytes. As instruções são dinâmicas para context_len/max_l, não
um arquivo estático único. Scratch não é memória local total: faltam
FIFOs, código, stack, alinhamento e outros estágios. Os 105 testes passaram.

A ponte conserva os quadros e buffers antigos. A região Q ocupa
1.966.080 bytes de transporte, contendo 811.008 bytes IQ2 úteis. Não é
o loader compacto e não demonstra economia de RAM. Não há conclusão de
desempenho nesta etapa.

Após aprovar a camada na NPU, o próximo marco é um bundle separado da
engine com o gerador de sequências correspondente ao novo array e Q IQ2
somente na camada 0. Será preciso provar o consumo no runlist durante a
geração real. A ABI preservada não permite trocar a imagem mantendo uma
sequência de outra configuração. Servidor, modelo IQ2 completo, redução
global de memória e tokens/s continuam fora desta prova isolada.
