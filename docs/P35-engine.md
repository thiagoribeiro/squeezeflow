# P3.5 — ligar o array de decode ao motor

A camada SWA com Q IQ2 passou na NPU em 20 checagens nos contextos
37/511/512/700. A próxima validação usa o motor real, inicialmente com
todos os pesos Q4NX, para conferir os quatro tipos de camada e geradores
antes de injetar IQ2 no modelo.

## Executar

```bash
bash scripts/start-p35-engine.sh
```

O comando confere/recompila o bundle e executa dois servidores sequenciais,
ambos pertencentes ao coletor e encerrados ao terminar:

1. Baseline P0, dez requisições, warmup e repetição da primeira.
2. Candidato com array misto de decode, mesmas requisições e pesos.

É **Q4NX passthrough**: o candidato contém o decoder IQ2, mas os pesos
do modelo ainda não têm quadros IQ2. O prefill continua P0 nos dois braços.
O resultado esperado é `engine_decode_passthrough_pass` em
`artifacts/p3/engine-bridge/run-*/result.json`. Não aprova decode IQ2.

### Repetir o candidato após a correção do adaptador

A tentativa `run-20261204T173512.429066Z` completou o baseline, mas o
candidato falhou antes de capturar a primeira entrada de decode. O
adaptador havia trocado SWA/global e seus tipos skip, e a captura exigia
o código 1 para SWA, enquanto o enum real usa 0. As duas falhas foram
corrigidas. A tentativa seguinte terminou a geração, mas reprovou a
comparação numérica, como descrito abaixo.
Diagnóstico: `artifacts/p3/engine-bridge/type-dispatch-fix.json`.

Não é necessário repetir o baseline aprovado:

```bash
bash scripts/start-p35-engine.sh --reuse-baseline \
  artifacts/p3/engine-bridge/run-20261204T173512.429066Z/baseline
```

O coletor confere conclusão, versão, parâmetros, biblioteca e a repetição
desse baseline antes de reutilizá-lo por link de leitura. Continua exigindo
igualdade dos payloads e hashes dos pesos entre os dois braços. Não muda
os critérios numéricos e não transforma tempos de sessões distintas em
uma comparação válida de desempenho. Sem a opção, refaz ambos os braços.

### Candidato terminou; comparação numérica reprovada

`run-20261204T202618.139763Z` concluiu warmup e dez requisições. Foram
341 etapas de decode confirmadas pelo runlist e captura real da camada
0 em contexto 83. Nos dez pares, texto, raciocínio e todos os 32 tokens
coincidiram. Porém, só dois pares mantiveram todos os conjuntos top-5;
a maior diferença de logprob selecionado foi 0,010400772 e das alternativas
comuns foi 2,0. A repetição do baseline teve diferença zero nos dois
indicadores. Isso reprova o critério original. A origem ainda não foi
localizada; não se atribui a diferença automaticamente à quantização IQ2,
pois os dois modelos continuam inteiramente Q4NX no decode.

O coletor agora salva os dez resultados numéricos e os índices reprovados
mesmo quando lança erro, e registra despacho/captura antes da comparação.
O relatório antigo não é reescrito. A análise adicional em
`artifacts/p3/engine-bridge/diagnosis-20261204T203338.837967Z/result.json`
confirma conclusão e captura, sem aprovar o motor.

O próximo comando evita repetir o modelo inteiro:

```bash
bash scripts/start-p35-diagnose.sh \
  artifacts/p3/engine-bridge/run-20261204T202618.139763Z
```

Ele reaplica os cinco buffers capturados à camada original do FastFlowLM,
ao DecodeLayer padrão do IRON e ao array modificado. Cada implementação
roda duas vezes, em processos independentes e com buffers novos. Todas
usam contexto 83 e max_l 4096; o gerador original recebe L=84, como no
motor, e os geradores IRON recebem context_len=83 e acrescentam um
internamente. A referência CPU da camada foi calculada e é finita.

As saídas completas x/KV são preservadas, comparadas em bits entre os
três caminhos e contra os limites oficiais da camada, sem ampliar esses
limites. Um erro numérico fica no relatório com as saídas para análise.
Este replay investiga somente a primeira camada SWA; mesmo um resultado
exato não aprova as demais camadas ou o motor completo. Nenhum peso IQ2
é injetado por esse diagnóstico.

### Camada 0 exata; comparar a cadeia inteira

`diagnosis-20261204T203814.767079Z/result.json` confirmou os seis
despachos. x inteiro (8.192 elementos) e KV inteiro (262.144 elementos)
foram idênticos em bits entre original, IRON padrão e array misto, nas
duas repetições. Também coincidiram em bits com a referência CPU. Foram
alterados 1.536 elementos de x e 512 de KV em relação à entrada; não
foi uma operação vazia. A aprovação é somente dessa camada/entrada.

A primeira diferença numérica do warmup antigo aparece no token 8;
no Trial 1 aparece dentro dos primeiros cinco tokens. O próximo teste
investiga o Trial 1, após um warmup curto, e até quatro passos de decode:

```bash
bash scripts/start-p35-shadow.sh
```

Ele cria um bundle separado em `artifacts/p3/engine-shadow/bundle/`,
preservando as bibliotecas P0, prefill e candidato anterior. Cada passo
clona x e os caches KV do modelo. Para cada camada, original/IRON/misto
recebem cópias idênticas de x/KV e os pesos reais Q4NX; a saída original
alimenta a próxima camada do diagnóstico. Caches compartilhados conservam
os índices originais (SWA 13, global 14). São cobertos os quatro tipos,
inclusive global e os dois skip. Os buffers reais de x/KV não são usados
como saída desses despachos privados.

Se uma camada diferir, salva a primeira entrada completa, os três pares
de saídas x/KV, tipo, índice, cache, token e contexto. Se todas as camadas
coincidirem, compara x e todos os caches privados finais com o runlist
misto real depois do wait e antes do LM head. Assim distingue diferença
de cálculo por camada de diferença da integração no runlist.

O servidor faz um warmup e uma requisição medida de cinco tokens, ambos
com o prompt do coletor. A observação ignora o warmup; a captura inicial
antiga, se presente, continua sendo do warmup. O coletor exige Trial 1,
camadas/tipos/caches em ordem, três despachos concluídos por camada,
comparações coerentes de bits e todos os caches na comparação final.
Uma diferença é um resultado do diagnóstico, não aprovação do motor.
Se não houver diferença, precisa completar os quatro passos. Isso ainda
não cobre dez gerações longas nem autoriza IQ2 no decode.

A tentativa `engine-shadow/run-20261204T210707.991758Z` parou no parser
antes de abrir o servidor: o coletor comum exigia dez iterações. Agora
o chamador shadow solicita explicitamente `diagnostic_only=True` pela
API Python, permitindo uma iteração com relatório marcado como diagnóstico
e sem validade de comparação de desempenho. A CLI normal continua exigindo
dez iterações; contexto mínimo, contagem positiva e critérios numéricos
permanecem. O teste de regressão percorre a chamada real shadow → coletor
→ parser até a verificação de dispositivo, com essa verificação simulada.

### Primeira diferença: camada 9/global no segundo passo

`engine-shadow/run-20261204T211421.908484Z/result.json` completou 135
despachos privados. Todas as 35 camadas no contexto 83 foram exatas,
assim como x e os quinze caches finais do runlist real. No contexto 84,
as camadas 0–8 continuaram exatas. A camada 9/global foi a primeira
divergente: IRON padrão e array misto coincidiram; ambos diferiram do
original em 1.312 elementos de x e 240 do novo KV. Entradas e três
pares de saídas ficaram em `shadow/first-layer-difference/`.

A referência CPU recalculada coincidiu em bits com o original. IRON e
misto tiveram L2 relativo de x 0,012732746, acima do limite oficial 0,01;
K 0,001110183 e V 0,001896799 ficaram abaixo de 0,002. Nenhum limite mudou.

Uma análise contrafactual CPU altera somente o elemento 712 da primeira
normalização de 0,173828125 para 0,1748046875 (bits 15922 → 15923).
Essa única alteração reproduz exatamente todo x e KV registrados pelo
IRON/misto. Os candidatos vieram de pequenas perturbações do fator RMS,
sem índice fixo na implementação. Isso não mede o intermediário real da
NPU nem prova ainda qual operação arredondou diferente. A análise usa
cópias privadas das funções CPU; a referência, os pesos e os inputs
enviados à NPU não recebem essa alteração.

O próximo comando é:

```bash
bash scripts/start-p35-rms.sh \
  artifacts/p3/engine-shadow/run-20261204T211421.908484Z
```

Ele mede a primeira normalização em dois operadores isolados e reaplica
a camada capturada com IRON padrão, array misto atual e uma variante
experimental. A variante muda a expressão de multiplicação ponderada
de RMS no kernel residual; conserva RMS scale, ABI e fluxo da camada.
Ela não substitui o operador aceito nem os bundles do motor. O header
instalado é conferido por hash e permanece intacto.

São duas execuções por operador, dez despachos. As saídas BF16 e o fator
RMS em fp32 são preservados, assim como x/KV completos da camada. O
replay também confere se os controles reproduzem o resultado registrado
dentro do motor. A captura tem x físico maior que o operador: só permite
remover padding verificado como zero; valida shapes/padding durante a
preparação, antes de despachar. A referência CPU original e os bits do
original continuam sendo o alvo. Cinco operadores compilaram em
`artifacts/p3/rms-boundary/run-20261204T212840.740230Z`; os 121 testes
host passaram. A hipótese experimental ainda precisa ser testada na NPU.

### RMS corrigido na NPU; validar o motor completo

`artifacts/p3/rms-boundary/run-20261204T220623.601887Z/result.json`
completou os dez despachos. A medição SDK mostrou exatamente um
intermediário divergente, índice 712: bits 15923 contra 15922 da CPU.
A expressão corrigida eliminou essa diferença nos dois testes. O fator
RMS fp32 foi idêntico nas duas implementações (bits 1058536602).
O replay da camada completa corrigida deu x/KV idênticos em bits à
CPU e ao original nas duas repetições. Os controles SDK/misto reproduziram
as diferenças anteriores de 1.312 elementos x e 240 KV, com erro x acima
do limite oficial. As saídas foram relidas e comparadas independentemente;
consolidação em `artifacts/p3/rms-boundary/decision.json`.

O próximo comando é:

```bash
bash scripts/start-p35-rms-engine.sh
```

Ele cria `artifacts/p3/engine-rms/bundle/` com os mesmos hooks e geradores
do adaptador, usando `ExperimentalRMSLayer` para cada tipo. A compilação
exige a validação nativa, hashes de suas fontes intactos e a mesma imagem
validada na captura. P0, prefill, candidato antigo e bundle shadow são
conferidos por hash e preservados. O SDK instalado não é alterado.

O coletor recebe `--build-root artifacts/p3/engine-rms` e reaproveita
o baseline em `engine-bridge/run-20261204T173512.429066Z/baseline`.
Confere identidade dos pesos, payloads e biblioteca; faz warmup e dez
requisições de 32 tokens, com contexto 2048 e as mesmas seed/temperatura.
Texto, tokens e top-5 precisam coincidir, e logprobs não podem superar
a variação observada na repetição do baseline (zero). O relatório salva
a variante RMS e o snapshot do build selecionado. A reutilização do
baseline serve à comparação numérica; tempos entre sessões continuam
sem validade como comparação de desempenho. Os 123 testes host passaram.

Essa correção validada em uma camada ainda não aprova o motor completo,
não injeta pesos IQ2 e não demonstra economia global de RAM.

### Resultado do motor com RMS corrigido: melhor, ainda reprovado

`engine-rms/run-20261204T221956.586173Z/result.json` confirmou 341
etapas de decode e as dez gerações. Todos os 320 tokens medidos
coincidiram. A maior diferença de logprob selecionado caiu de
0,010400772 para 0,0003261566; oito pares tiveram esse logprob exato.
Os conjuntos top-5 coincidiram em oito dos dez pares, contra dois na
versão anterior. Apenas o Trial 5 passou integralmente. Diferenças
nas probabilidades das alternativas ainda reprovam nove pares;
o maior desvio entre alternativas comuns foi 1,625. Não se afrouxou
o critério (a repetição do baseline continua com variação zero).

No Trial 6 a primeira diferença restante já aparece no token de índice
4 (quinto token). O próximo teste usa esse caso curto:

```bash
bash scripts/start-p35-rms-shadow.sh
```

O bundle `engine-rms-shadow` usa a mesma imagem corrigida aprovada no
replay de RMS. Faz warmup e seis requisições de cinco tokens, observando
somente os quatro passos de decode da sexta requisição medida. Cada
camada recebe cópias privadas idênticas, comparando original FastFlowLM
e candidato com RMS corrigido. O IRON padrão, cujo erro já foi medido,
não é um alvo de igualdade nessa variante; seu resultado anterior fica
preservado. A igualdade exigida com o original continua sendo em bits.

Se houver diferença, salva entrada e saídas original/corrigida da
primeira camada que divergir. Se todas as camadas coincidirem, compara
x e todos os caches com o runlist real. O relatório grava trial, limite
de passos, variante RMS, conjunto de implementações e contagens; o
coletor valida esses dados contra o build solicitado. O modo antigo
de três implementações continua disponível. Os 125 testes host passaram.
Compilação pronta; execução nativa desse diagnóstico pendente.

### Último diagnóstico e mudança de prioridade para o loader

`engine-rms-shadow/run-20261204T224256.305690Z` completou 214 despachos.
Os três primeiros passos e seus runlists foram exatos. No quarto passo,
contexto 86, a camada 1/SWA diferiu em 955 elementos de x; KV continuou
exato. Ao recalcular a CPU, o candidato corrigido coincide em bits;
o original tem L2 relativo de x 0,002122743, dentro do limite oficial
0,01. Ambos passam esse teste de camada. Isso não aprova a comparação
estrita do motor, cuja reprovação continua registrada.

Conforme a prioridade reafirmada pelo usuário, o trabalho principal segue
para pesos compactos e economia real de memória na inferência (P4).
A correção permanece necessária contra a referência GGML/dtype e os
limites numéricos apropriados; igualdade de bits com outra implementação
não é o único indicador. A camada capturada não demonstra qualidade de
um modelo inteiro, execução IQ2 completa ou economia global de RAM.
Velocidade será otimizada depois da primeira integração funcional.

Somente compilação:

```bash
.venv/bin/python scripts/build-p35-engine.py
```

## Imagem, sequências e cópia do motor

Global/SWA/global-skip/SWA-skip compartilham o mesmo array misto, com
geradores próprios de context_len/max_l. Imagem e geradores vêm dos
mesmos operadores compilados. Todos os runs usam o contexto que o motor
registra como `layer.xclbin`, sem misturar contextos no runlist.

O enum do motor é uma máscara: SWA=0, global=1, SWA-skip=2,
global-skip=3. Ele não segue a ordem de iteração de LayerType no Python.
O adaptador agora seleciona os geradores por nomes, com teste C++ usando
o enum real do SDK e static_assert na compilação da extensão. Erros de
criação de run, dispatch imediato e captura são registrados com o estágio
e a mensagem antes de propagar o erro ao servidor.

Os hooks cobrem criação do runlist, dispatch imediato e prefill token
a token. Este coletor exige o caminho runlist do host atual; os outros
caminhos não são aprovados apenas porque compilaram. Os índices de KV
compartilhado são os originais. O preload mantém a sequência vazia do SDK.

O bundle fica em `artifacts/p3/engine-bridge/bundle/`. Biblioteca P0,
imagem original de layer e biblioteca IQ2 de prefill são conferidas
antes/depois e preservadas. O cache CMake é reutilizado. Um hook guardado
pelo header normal ou de diagnóstico substitui apenas uma unidade de tradução pela cópia
no projeto. Um teste reconfigura o mesmo cache com outro header para
conferir que essa troca não vaza para builds P0.

A cópia de `gemma4e_npu.cpp` tem só duas linhas adicionadas: observação
após embedding e observação após o wait das camadas, antes do LM head.
O original instalado mantém seu hash. Cálculo e ordem das operações não
são modificados por essas duas linhas. A troca é exclusiva da extensão.

## Aceitação e captura

São exigidos dez pares com mesmos payloads, modelo, contexto, seed,
temperatura, limite de saída e hashes de pesos. As bibliotecas corretas
precisam estar mapeadas. Texto, tokens e conjuntos top-5 devem coincidir;
as diferenças de logprobs não podem superar as observadas ao repetir a
própria requisição no baseline. Não há tolerância nova para o candidato.

A observação pós-wait registra `DECODE_DONE` depois da conclusão das
camadas, com contagem consecutiva, contexto e estado completed. O coletor
confere essa contagem contra os tokens gerados. A geração deve terminar.

Na primeira chamada verdadeira de decode, depois do embedding do token,
capturam-se x, proj/rms/rope_rms da camada 0 e seu KV antes das camadas.
São dados reais do modelo/geração, não uma linha do prefill ou uma fixture
sintética. O manifesto registra contexto, token, tamanhos e hashes. O x
do motor tem 8.192 elementos por padding; os primeiros 4.608 são semânticos.
Esse contrato tem teste de regressão, sem truncamento silencioso. O coletor
exige também consulta CPU finita no layout capturado.

A captura é de entrada. Não se afirma capturar a saída interna da camada
0 no motor. Esses dados serão usados para validar a ponte IQ2 com os
demais pesos e ativações reais.

## Situação e próxima etapa

`artifacts/p3/engine-bridge/build.json` tem `extension_built` e
`hardware_dispatch: false`. Os quatro tipos compartilham uma imagem e
a biblioteca compilou com seus geradores. Os três artefatos protegidos
mantiveram os hashes. Os 125 testes host passaram. O candidato corrigido
terminou a geração e reprovou a comparação numérica. O diagnóstico triplo
da camada 0 passou na NPU, exato inclusive contra CPU. A extensão separada
por camada/runlist encontrou a primeira divergência na camada 9/global,
segundo passo. A medição RMS confirmou o intermediário e a expressão
corrigida passou na camada capturada, com x/KV exatos. O motor com essa
correção terminou dez gerações com os mesmos tokens, mas ainda reprovou
probabilidades/top-5. O diagnóstico do primeiro erro restante, com a
imagem corrigida e alvo direto no original, está preparado.

Tempos/memória incluem a validação e a captura inicial; não demonstram
ganho de produção. Os dois braços usam Q4NX. A camada IQ2 isolada aprovada
permanece em `artifacts/p3/layer/layer-decision.json`.

Depois da compatibilidade, a etapa IQ2 precisa preservar uma distinção:
`proj_weights[0]` também alimenta o dequant do prefill Q4NX. Não marcar
esses bytes em lugar, pois quebraria o prefill. Preparar uma cópia
exclusiva para o decode da camada 0, marcar nela somente Q e passá-la
àquele dispatch, mantendo o original para prefill. Essa cópia e os
quadros antigos ainda não dão economia de RAM. Loader compacto e modelo
IQ2 completo continuam no P4.
