# Mega-Sena Explorer

Estudo estatístico do histórico da Mega-Sena: probabilidades exatas, testes de
aleatoriedade, simulação Monte Carlo e a conferência de todas as 50.063.860
combinações contra os sorteios já realizados.

> **Isto não é um sistema de previsão de números.** Num sorteio justo, toda
> combinação tem a mesma chance: 1 em 50.063.860 de acertar a sena. O projeto
> mede o quanto o histórico se afasta do acaso e trata qualquer desvio como um
> achado a auditar, não como estratégia de aposta.

**Autoria:** Jac Abreu · **Licença:** [Apache 2.0](LICENSE) (veja [Licença e citação](#licença-e-citação))

## O que o projeto faz

- **Probabilidades exatas** (`theory.py`) para apostas de 6 a 20 dezenas, conferidas com a tabela oficial da Caixa ([`reports/regras_caixa.md`](megasena/megasena-explorer/reports/regras_caixa.md)).
- **Testes de aleatoriedade** com correção para testes múltiplos (Bonferroni e Benjamini-Hochberg) e separação entre análise exploratória e confirmatória.
- **Hipóteses pré-registradas** em [`reports/hipoteses.md`](megasena/megasena-explorer/reports/hipoteses.md), com data e teste definidos antes de rodar.
- **Motor Monte Carlo em Go** (`go/cmd/megasim`), paralelo e reproduzível (mesma seed ⇒ mesmo resultado, com qualquer número de threads).
- **Trilha de aprendizado** (`megasena-learning/`): modelos treinados e avaliados contra o sorteio justo e contra históricos sintéticos com viés plantado, palpites registrados antes de cada sorteio e conferidos depois, e cada escolha metodológica comparada com a literatura (veja [Trilha de aprendizado](#trilha-de-aprendizado-megasenamegasena-learning) e [Embasamento acadêmico](#embasamento-acadêmico-o-que-a-literatura-diz-sobre-cada-escolha)).
- **Enumeração completa** (`go/cmd/megaenum`): cada uma das 50.063.860 combinações conferida contra todo o histórico em ~4 s, usando ~30 MB de RAM. O mesmo binário calcula as probabilidades exatas no cenário com viés.

## Requisitos

- Python ≥ 3.12 com o módulo `venv` (no Debian/Ubuntu: `sudo apt install python3-venv`)
- Go ≥ 1.27 (<https://go.dev/dl>); usa só a biblioteca padrão
- `make` e conexão com a internet na primeira instalação
- ~250 MB livres em disco para o cache da enumeração (`data/cache/`, fora do git)

## Preparação do ambiente

São dois projetos, cada um na sua pasta e com o seu `Makefile`:
[`megasena/megasena-explorer/`](megasena/megasena-explorer/) (os dados e a pesquisa) e
[`megasena/megasena-learning/`](megasena/megasena-learning/) (os modelos e os palpites). Cada
bloco de comandos deste README diz em qual pasta roda; o resumo está em
[Onde rodar cada `make`](#onde-rodar-cada-make).

**1. Instalar (uma vez só):**

```bash
git clone https://github.com/JacAbreu/independent-events-simulation.git
cd independent-events-simulation/megasena/megasena-explorer
make setup
```

O `make setup`:
1. cria um ambiente virtual Python em `~/python-environment/venv`, se ele ainda não existir;
2. instala o pacote `megasena` nas versões travadas em `python/requirements.lock`;
3. compila os binários Go (`go/bin/megasim` e `go/bin/megaenum`).

Para usar outra pasta, passe `VENV`, por exemplo `make setup VENV=.venv`. Depois, use
o mesmo `VENV` nos outros alvos do `make`.

**2. Ativar o ambiente (em cada terminal novo):**

```bash
source ~/python-environment/venv/bin/activate     # ou: source .venv/bin/activate
```

Sem ativar, o comando `python` é o do sistema, que não tem o pacote, e aparece o erro
`No module named megasena`. Também dá para não ativar e chamar o Python do ambiente
direto: `~/python-environment/venv/bin/python -m megasena.prob ...`.

**3. Conferir** (dentro de `megasena/megasena-explorer/`):

```bash
python -m megasena.prob 3 14 15 32 47 59
make test-fast   # testes rápidos (~40 s); `make test` roda todos, incluindo Go
```

## Onde rodar cada `make`

O `make` só lê o `Makefile` da pasta em que você está. A mensagem `make: *** No rule to make target 'X'`
quase sempre quer dizer pasta errada. Para rodar de qualquer lugar, use `make -C <pasta> <alvo>`, como em
`make -C ../megasena-explorer atualizar`.

| | `megasena/megasena-explorer/` | `megasena/megasena-learning/` |
|---|---|---|
| **Para quê** | baixar os resultados da Caixa e estudar o histórico: frequências, testes de aleatoriedade, simulações, chances de uma aposta | modelos que aprendem com o histórico, comparados ao acaso; registro e conferência de palpites e apostas |
| **Dados** | é **o dono** dos dados: só aqui se baixa e se regera o histórico | lê o histórico do explorer; não baixa nada sozinho |
| **Concursos usados** | 1–3091 (o resto fica reservado para o teste de H1), salvo `PERIODO=tudo` | treino e avaliação em 1–3091; os concursos novos entram só como dados de treino (versão atualizada) e na conferência dos palpites |
| **Alvos** | `setup`, `atualizar`, `data`, `tudo`, `geral`, `h1`, `relatorios`, `report`, `sim`, `test`, `test-fast`, `go`, `lock` | `setup`, `tudo`, `treinar`, `avaliar`, `poder`, `controles`, `aprendizado`, `palpite`, `apostas`, `virada`, `conferir`, `conferir-virada`, `bolao`, `test`, `go` |

**Mesmo nome, coisa diferente.** Quatro alvos existem nas duas pastas:

| Alvo | No explorer | No learning |
|---|---|---|
| `make tudo` | atualiza os dados, regera os relatórios das etapas 3 e 4, roda o `geral` de uma aposta e a situação de H1. Pede `DEZENAS="..."` (~2,5 min) | a rotina depois de cada sorteio: atualiza os dados (chama o explorer), `conferir`, `aprendizado` e `palpite`. **Grava no registro de palpites** |
| `make setup` | cria o venv, instala o pacote `megasena` e compila `megasim`/`megaenum` | faz o `setup` do explorer e depois instala o pacote `megalearn` e compila `megalearn`. Basta rodar este |
| `make test` | testes do explorer (~1 min) | testes do learning, Go e Python |
| `make go` | compila os binários do explorer | compila o binário do learning |

**Qual usar no dia a dia:**

| Situação | Pasta | Comando |
|---|---|---|
| Saiu um sorteio novo | `megasena-learning` | `make tudo`, depois `git commit` |
| Só baixar os resultados novos | `megasena-explorer` | `make atualizar` |
| Ver as chances de uma aposta | `megasena-explorer` | `make geral DEZENAS="..."` ou `python -m megasena.prob ...` |
| Registrar números que você escolheu ou apostou | `megasena-learning` | `make apostas APOSTAS="..." [PAGA=1]` |
| Montar apostas de bolão com o modelo | `megasena-learning` | `make bolao N=2 DEZENAS=9 SAIDA=bolao_9.txt` |
| Montar apostas pelos critérios do explorer (sem o modelo) | `megasena-explorer` | `python -m megasena.apostas escolher --n 2 --dezenas 9 --saida bolao_9.txt` |
| Regerar os relatórios da pesquisa | `megasena-explorer` | `make relatorios` |
| Mudou um modelo ou cenário | `megasena-learning` | `make treinar`, depois `make avaliar` |

Para listar os alvos de uma pasta com a descrição de cada um: `grep -E '^[a-z0-9-]+:.*##' Makefile`.

## Atualizar os resultados da Caixa

**Onde fica o histórico de resultados.** São três arquivos, todos em `megasena/megasena-explorer/data/`:

| Arquivo | O que é | Como atualizar |
|---|---|---|
| `megasena/megasena-explorer/data/raw/Mega-Sena-Resultado-Dataset.xlsx` | planilha oficial da Caixa (fonte principal) | `make atualizar` ou troca manual (abaixo) |
| `megasena/megasena-explorer/data/raw/ordem_sorteio.jsonl` | respostas da API da Caixa, uma linha por concurso; completa a planilha | `make atualizar` (ou `python -m megasena.ordem baixar`) |
| `megasena/megasena-explorer/data/processed/megasena_limpo.csv` | **o histórico que todas as análises leem** | **nunca à mão**: é gerado a partir dos dois acima por `make atualizar` ou `make data` |

Ou seja: para atualizar o CSV, atualize as fontes em `data/raw/` e regere o CSV pelo script.
Editar o CSV direto seria desfeito no próximo `make data` e quebraria o teste que confere o CSV contra o pipeline.

**Automático (recomendado):**

```bash
cd megasena/megasena-explorer
make atualizar
```

O `make atualizar` faz três passos e para, sem alterar nada, se algum deles falhar:

1. Tenta baixar a planilha oficial, do mesmo endereço do link "Download de resultados" do portal. Só troca a planilha atual se a nova passar na validação e repetir exatamente os concursos que a atual já tinha.
2. Baixa da API pública do portal de loterias os concursos que ainda faltam, até o último realizado. Esse passo existe porque a planilha oficial às vezes fica fora do ar (em 30/11/2026 o servidor respondia "documento não encontrado"). Se a conexão cair, é só rodar de novo: ele continua de onde parou.
3. Regera `data/processed/megasena_limpo.csv` a partir da planilha, completada pela API nos concursos que ela ainda não tem. Onde as duas fontes têm o mesmo concurso, elas precisam concordar; a conversão da API foi conferida nos 3.091 concursos e bateu em todas as colunas.

**Manual**, se preferir a planilha: ela fica **sempre neste caminho e com este nome exato**:

```
megasena/megasena-explorer/data/raw/Mega-Sena-Resultado-Dataset.xlsx
```

1. Baixe a planilha na página oficial: <https://loterias.caixa.gov.br/Paginas/Mega-Sena.aspx>, link **"Download de resultados"**.
2. O arquivo baixado costuma vir como `Mega-Sena.xlsx`. **Renomeie** para `Mega-Sena-Resultado-Dataset.xlsx` e **substitua** o arquivo antigo em `data/raw/`. Não edite a planilha: ela precisa ter a aba `MEGA SENA` como a Caixa publica.
3. Rode `make data`. Ele confere os dados antes de gravar: nenhum concurso faltando ou repetido, dezenas entre 1 e 60 e distintas, datas em ordem. Se algo falhar, ele para e não altera nada.

O resultado vai para `data/processed/megasena_limpo.csv`, que **nunca deve ser editado à mão**.

Depois de atualizar, **as análises continuam usando só os concursos 1 a 3091, de propósito**. Os concursos 3092 a 3541 estão reservados para o teste confirmatório da hipótese H1 ([`reports/hipoteses.md`](megasena/megasena-explorer/reports/hipoteses.md)). Analisar esses concursos antes do teste invalidaria o teste.
A única exceção é a trilha de aprendizado: a versão **atualizada** do palpite e o `make aprendizado` usam os
concursos novos **só como dados de treino** (contagens), sem calcular acertos, ΔLL nem p neles (veja
[Palpites registrados e conferência](#palpites-registrados-e-conferência)).

## Uso

**Dois modos de período:**

| Modo | Concursos | Para quê |
|---|---|---|
| padrão | **1 a 3091** | o histórico em que a pesquisa foi feita; preserva o teste de H1 |
| `--tudo` (ou `make ... PERIODO=tudo`) | **1 até o último** | ver tudo o que já foi sorteado; a saída avisa que inclui concursos reservados |

E o teste da hipótese H1 roda à parte, sempre com os trechos registrados (A = 1546–3091, B = 3092–3541):

```bash
python -m megasena.h1             # ou: make h1. Situação do teste; o resultado sai quando B tiver os 450 concursos
python -m megasena.h1 --parcial   # o parcial com os concursos de B que já existem (exploratório, NÃO confirmatório)
```

**Por que existem os dois.** A suspeita sobre a 10 e a 26 nasceu olhando os concursos 1 a 3091; testá-la
nesses mesmos concursos seria circular. Por isso o teste usa só concursos que ainda não existiam quando a
hipótese foi registrada. O modo `--tudo` olha esses concursos; usá-lo para estudar a frequência das dezenas
antes de o teste terminar compromete o teste (as outras análises não afetam H1). Os relatórios das etapas
3 e 4 não mudam com o modo.

**Tudo de uma vez** (dentro de `megasena/megasena-explorer/`):

```bash
make tudo DEZENAS="3 14 15 32 47 59"                 # atualiza, regera os relatórios, roda o geral e a situação de H1 (~2,5 min)
make tudo DEZENAS="3 14 15 32 47 59" PERIODO=tudo   # o mesmo, com o geral até o último concurso
```

O `make tudo` roda, em ordem, e para no primeiro erro:

1. `make atualizar`: baixa os concursos novos e regera `data/processed/megasena_limpo.csv` (precisa de internet);
2. `make relatorios`: regera todos os relatórios, ou seja, `make report` (`reports/etapa3.md`) e `make sim` (`reports/etapa4.md` e `reports/benchmark.md`; o passo mais pesado, ~70 s em todos os núcleos);
3. `make geral`: todas as análises da aposta e a visão geral;
4. `make h1`: a situação do teste confirmatório de H1.

Ele regrava arquivos versionados em `data/` e `reports/`; confira com `git diff` antes de commitar.
Mesmo com concursos novos baixados, nenhum desses passos usa os concursos depois do 3091.

Só as análises da aposta, sem baixar nada nem mexer em relatórios (dentro de `megasena/megasena-explorer/`):

```bash
python -m megasena.geral 3 14 15 32 47 59            # as análises da tabela abaixo e, no fim, uma visão geral (~12 s)
python -m megasena.geral 3 14 15 32 47 59 --resumo   # só a visão geral
make geral DEZENAS="3 14 15 32 47 59"                # o mesmo, pelo make
```

O `geral` não baixa nada: do `ordem` ele roda só o `analisar` (o `baixar` e o `conferir` acessam a API da Caixa).

Cada análise também roda sozinha:

| Comando | O que responde |
|---|---|
| `python -m megasena.prob 3 14 15 32 47 59` | Chances exatas da aposta, conferência por simulação, e em que sorteios ela teria feito quadra, quina ou sena (e com quais dezenas) |
| `python -m megasena.prob 3 14 15 32 47 59 --vies` | O mesmo, mais um cenário **hipotético** em que o desvio de frequência visto desde 2013 seria real |
| `python -m megasena.todas 3 14 15 32 47 59` | Todas as combinações conferidas contra o histórico, e onde a sua fica entre elas |
| `python -m megasena.todas 3 14 15 32 47 59 --vies` | Chance exata de sena das 50 milhões de combinações no cenário hipotético com viés |
| `python -m megasena.preditiva 3 14 15 32 47 59` | Chance levando o histórico em conta, por média bayesiana entre "máquina justa" e "máquina com viés" |
| `python -m megasena.repetidas --faixa 4` | Quadras (ou pares, ternos, quinas) que mais se repetiram, comparadas com históricos simulados |
| `python -m megasena.virada` | Padrões nos sorteios da Mega da Virada e na popularidade das combinações |
| `python -m megasena.ordem baixar\|conferir\|analisar` | Ordem de extração das dezenas (API da Caixa) e o teste H5 |
| `python -m megasena.apostas escolher` | 20 apostas pelos critérios da pesquisa: espalhadas (mais prêmios menores), pouco populares (menos rateio) e inclinadas para o viés hipotético, comparadas com 20 aleatórias |
| `python -m megasena.apostas quadras` | Montagens de 20 apostas a partir das quadras que mais saíram, comparadas entre si |
| `python -m megasena.apostas avaliar "02 10 13 27 41 53/04 18 21 35 37 38"` | As mesmas medidas para as suas apostas: sena exata (justa e com viés) e chance de quadra ou quina em alguma delas |

Dados e relatórios, um de cada vez (dentro de `megasena/megasena-explorer/`):

```bash
make atualizar  # baixa os resultados novos e regera data/processed/
make relatorios # todos os relatórios de uma vez (report + sim), sem baixar nada
make data       # só regera data/processed/ a partir de data/raw/
make report   # reports/etapa3.md (testes de aleatoriedade)
make sim      # reports/etapa4.md e reports/benchmark.md (motor Go)
```

## Principais resultados até agora

- As distribuições de soma, ímpares, consecutivos, repetições e atrasos batem com a teoria.
- **Frequência das dezenas (achado em aberto):** a 10 saiu 365 vezes e a 26 saiu 250, contra 309 esperadas. O desvio se concentra a partir de 2013. A hipótese H1 está registrada, e o teste confirmatório está congelado para os concursos 3092 a 3541.
- Mesmo supondo esse viés real, a melhor combinação possível teria sena 1 em 28 milhões em vez de 1 em 50 milhões. Estratégias de dezenas "quentes" ou "frias" empatam com a aleatória num sorteio justo.
- A distribuição de quantas vezes cada uma das 50 milhões de combinações teria premiado tem a forma que o acaso daria.

Detalhes, números e ressalvas: [`reports/`](megasena/megasena-explorer/reports/) e [`CLAUDE.md`](megasena/megasena-explorer/CLAUDE.md).

## Como a exploração e o aprendizado se relacionam

São duas formas de fazer **a mesma pergunta**: a frequência das dezenas foge do acaso de um jeito que
se repete? O explorer responde com testes estatísticos sobre o histórico; o learning responde treinando
modelos que tentam prever o próximo concurso e medindo se eles batem o 10% fora da amostra.

**Dependência (só num sentido).** O learning usa o explorer; o explorer não usa o learning.

| O learning usa do explorer | Para quê |
|---|---|
| o histórico (`data/processed/megasena_limpo.csv`, via `make atualizar` do explorer) | treinar os modelos e conferir os palpites |
| o pacote `megasena` (`power.calibrate_weights`, `apostas.choose`) | gerar os históricos sintéticos com viés plantado e montar as apostas do `make bolao` |
| o achado em aberto (a 10, a 26, o corte de 2013) | motivar os cenários de viés e a dezena acompanhada no `make aprendizado` |
| a reserva dos concursos 3092–3541 | os dois testes confirmatórios (H1 do explorer, HL1 do learning) usam o mesmo trecho e terão correção conjunta |

**Onde os resultados concordam:**

- **Há desvio no passado.** O explorer vê a 10 alta e a 26 baixa (qui² com p ≈ 0,004; a frequência acumulada,
  usada como previsão, ganha do nulo com p = 0,006). O learning vê o mesmo: o melhor modelo ganha dos históricos
  justos (5 de 18 testes resistem a Holm; *reality check* p = 0,002).
- **As mesmas dezenas.** As 6 mais pesadas no viés hipotético do explorer são 10 27 35 38 46 53; as 6 mais
  prováveis no modelo do learning são 10 11 27 35 38 53. Cinco em comum.
- **Nenhum ganho para quem aposta.** No explorer, as "6 mais frequentes" acertam 0,602 por concurso contra
  0,600 ao acaso; no learning, o IC do ΔLL contém o zero e o top-6 fica entre 0,594 e 0,623. Os dois dizem:
  o passado não foi uniforme, mas isso não vira previsão útil.

**Onde ainda não concordam:**

- **Quando o desvio começou.** O explorer escolheu 2013 (concurso 1546) olhando os dados, e o teste
  multivariado de ponto de mudança apontou 1738 (2015, p = 0,047). O modelo com ponto de mudança do learning
  põe o início, em média, por volta do concurso 1005–1024 ([`reports/aprendizado.md`](megasena/megasena-learning/reports/aprendizado.md)).
  Os sintéticos mostram que esse modelo localiza mal o ponto (erra centenas de concursos), então a
  diferença não decide nada.

**O que decide:** os concursos 3092–3541. O explorer testa H1 (já registrada em
[`reports/hipoteses.md`](megasena/megasena-explorer/reports/hipoteses.md)); o learning testa HL1, ainda em
rascunho em [`reports/hipoteses.md`](megasena/megasena-learning/reports/hipoteses.md) e que precisa ser
fechada antes de usar esses concursos. Os palpites registrados a cada sorteio são uma prévia, não o teste.

## Trilha de aprendizado (`megasena/megasena-learning/`)

Modelos que estimam a chance de cada dezena no próximo concurso, sempre comparados ao
sorteio justo (10%) e a históricos sintéticos: justos, para medir falsos positivos, e com
viés plantado, para medir o poder. Detalhes em [`CLAUDE.md`](megasena/megasena-learning/CLAUDE.md)
e [`reports/treino.md`](megasena/megasena-learning/reports/treino.md).

```bash
cd megasena/megasena-learning
make treinar      # treina e avalia os modelos; a 1ª vez ~5 min de CPU, repetida segundos (~180 MB de RAM)
make avaliar      # houve aprendizado? Holm, reality check de White, IC do ΔLL, posição média e top-6 com z
make poder        # curva de poder: quanto viés os modelos conseguem ver
make aprendizado  # o que o modelo aprendeu com cada concurso novo desde o 3091 (sem acertos nem p)
make palpite      # registra os palpites para o próximo concurso: modelo, 2 aleatórias e 5 estratégias (sem apostar)
make apostas APOSTAS="01 02 03 04 05 06/07 08 09 10 11 12" [PAGA=1]   # registra os SEUS números
make virada  APOSTAS="..." [PAGA=1]   # o mesmo para a Mega da Virada
make conferir     # depois do sorteio: sorteio real × palpites sugeridos × suas apostas × seus palpites
make conferir-virada                  # só a Mega da Virada
make tudo         # rotina depois de cada sorteio: atualizar → conferir → aprendizado → palpite
make bolao N=2 DEZENAS=9 [SAIDA=bolao_9.txt]   # apostas de bolão com o modelo (mesma chance real de qualquer aposta)
```

O `make treinar` só precisa rodar de novo quando mudam os modelos, os cenários ou as regras de
escolha: com os mesmos dados ele dá o mesmo resultado. Os concursos novos entram pelo `palpite`
(versão atualizada) e pelo `aprendizado`.

O treino reaproveita o que já foi calculado: cada histórico sintético depende só da seed e
do seu índice, então os arquivos (`data/synth/`) e as pontuações de cada histórico
(`data/cache/`) são guardados com a configuração e o código que os geraram. Mesma configuração:
reaproveita; mais históricos pedidos: calcula só os que faltam; código ou cenário diferente:
recalcula. Cada execução acrescenta uma linha em
[`reports/treinos.jsonl`](megasena/megasena-learning/reports/treinos.jsonl), e o `treino.md`
mostra a evolução entre rodadas (rodada com a mesma entrada precisa dar o mesmo resultado).

### Palpites registrados e conferência

Depois de cada sorteio:

```bash
make -C ../megasena-explorer atualizar   # baixa o concurso novo (a API da Caixa às vezes demora algumas horas)
make conferir                            # confere o que foi registrado para ele
make aprendizado                         # o que o modelo aprendeu com o concurso novo
make palpite                             # registra os palpites do próximo concurso
git commit                               # antes do sorteio: o commit é a prova de data
```

As quatro primeiras linhas são o `make tudo`.

Tudo vai para [`registro/palpites.jsonl`](megasena/megasena-learning/registro/palpites.jsonl), que
**só cresce**: nada é editado. Um palpite gravado depois das 11h do dia do sorteio não conta.

- **Duas versões do modelo** (desde 02/12/2026): a **congelada**, treinada só com os concursos 1–3091,
  é o teste fora da amostra limpo; a **atualizada** conta também os concursos sorteados depois. O
  modelo e os hiperparâmetros são os mesmos nas duas, escolhidos em 1–3091. Como um concurso a mais
  quase não muda contagens de mais de 3 mil, as duas costumam sugerir as mesmas dezenas
  ([`reports/aprendizado.md`](megasena/megasena-learning/reports/aprendizado.md) mostra isso concurso a concurso).
- **Grupos de comparação:** duas apostas aleatórias (controle) e cinco estratégias de regra fixa, escritas
  antes dos concursos que vão jogar: quadras que mais se repetiram, quentes (todo o histórico e
  últimos 100), atrasadas, repetir o último concurso. Num sorteio justo, todas acertam em média
  0,6 dezena por aposta de 6; o placar acumulado mostra se alguma se afasta disso.
- **Seus números:** `make apostas` registra números escolhidos por você. Com `PAGA=1` eles contam como
  **apostas pagas**; sem isso, como **palpites seus, não apostados**. Os dois aparecem e se acumulam
  separados, nunca somados. Registrar de novo os mesmos números com `PAGA=1` marca-os como pagos (uma
  linha de correção, sem editar a antiga). Aposta registrada depois do sorteio só conta com o horário
  do comprovante da Caixa (`COMPRADO="dd/mm/aaaa hh:mm"`).
- **Mega da Virada:** `make virada` aceita registros em dias diferentes, cada um com a sua data. Como o
  número do concurso não se sabe de antemão, ele é resolvido pela data (31/12 ou 01/01) quando sair.
- **O `conferir`** mostra, por concurso: 1) o sorteio real; 2) os palpites sugeridos com os acertos
  marcados; 3) suas apostas pagas; 4) seus palpites; e como o modelo via cada dezena sorteada
  (posição no ranking, probabilidade, ΔLL). No fim, os acumulados contra o acaso.

### Terminologia: os dois aprendizados

O treino separa duas perguntas, cada uma com os seus cenários sintéticos e o seu modelo
escolhido:

| Nome no projeto | Pergunta | Termo na literatura |
|---|---|---|
| **Aprendizado do todo** | O sorteio favorece alguma dezena ao longo de toda a história? | Viés **estacionário**, ou homogêneo no tempo: uma proporção constante, estimada com a amostra inteira. O cenário "crescente" é uma mudança gradual (*gradual change*, *drift*; em aprendizado de máquina, *concept drift*) que atravessa a história inteira. |
| **Aprendizado de um ponto em diante** | O sorteio era justo e passou a favorecer alguma dezena a partir de um concurso desconhecido? | **Detecção de ponto de mudança** (*change-point detection*) com um único ponto e mudança abrupta, em degrau (*step change*). Em econometria, **quebra estrutural** (*structural break*). |

**Correção de nome (01/12/2026):** o segundo aprendizado se chamava "aprendizado de mudança".
O nome foi trocado porque "mudança", sozinho, é ambíguo: pode ser uma mudança de regra, de
equipamento ou de comportamento dos apostadores, e não diz *o que* muda nem *como*. O nome
atual descreve o que o cenário testa: um viés que existe de um certo concurso em diante,
num ponto que o modelo não conhece. O termo técnico **ponto de mudança** (*change point*)
continua sendo usado no sentido estatístico, para o concurso em que o viés começa.

### Terminologia: "modelo" quer dizer estimador clássico

Neste projeto, **modelo** é uma regra que olha os concursos passados e devolve a probabilidade
de cada dezena no próximo concurso: um **estimador** da estatística clássica (contagem com
Bayes empírico beta-binomial, janelas, regressão logística). Acrescentar uma **variante de
estimação** (por exemplo, com ponto de mudança ou esquecimento exponencial) **não é uma
estratégia matemática nova**: é outra forma, já estabelecida na literatura, de procurar um
viés caso ele exista.

Não há estratégia nova a descobrir. Em jogos de eventos independentes e justos, nenhum
sistema de escolha muda a probabilidade de ganhar (Halmos, 1939). Se o sorteio é justo, não há
o que aprender; se não é, a ferramenta para descobrir é a estatística clássica. O valor do
projeto está no rigor de aplicá-la: controles com viés conhecido, correção para muitos testes,
separação entre o exploratório e o confirmatório e palpites registrados antes do sorteio.

### Resultados do treino até agora (exploratório)

Números de [`reports/treino.md`](megasena/megasena-learning/reports/treino.md) e
[`reports/poder.md`](megasena/megasena-learning/reports/poder.md), gerados por `make treinar` e
`make poder` em 01/12/2026. **Poder** é a fração dos históricos sintéticos com viés plantado em
que o modelo supera 95% dos históricos justos. Ele mede se o modelo *consegue ver* um viés que
existe, e 5% equivale a não ver nada.

**Poder médio por aprendizado (6 cenários sintéticos, 500 históricos cada):**

| Modelo | Aprendizado do todo | Aprendizado de um ponto em diante |
|---|---|---|
| Ponto de mudança: média bayesiana sobre os pontos possíveis (`bayes_ponto`, **escolhido nos dois** desde 01/12/2026) | 66% | **34%** |
| Contagem bayesiana com todo o passado (escolhido até a entrada do `bayes_ponto`) | 61% | 20% |
| Contagem com janela de 1.500 concursos | 54% | 19% |
| Contagem com janela de 1.000 concursos | 49% | 18% |
| Janela escolhida por validação (`bayes_auto`) | 47% | 14% |
| Regressão logística com atributos de apostador | 33% | 12% |
| Contagem com janela de 500 concursos | 33% | 10% |

- **Estimar o ponto ajudou; cortar o passado com janela fixa, não.** Entre as contagens com
  janela, a que usa todos os concursos foi a melhor até nos cenários em que o viés começa no meio
  da história. Já o `bayes_ponto`, que pondera todos os pontos de início possíveis e a hipótese
  "sem viés", subiu o poder do aprendizado de um ponto em diante de 20% para 34% (e de 61% para
  66% no do todo), com a mesma taxa de alarme falso.
- **Ele não localiza bem o ponto.** Nos sintéticos, o ponto médio estimado erra por centenas de
  concursos (viés plantado no 1546: estimado em média no 1769). Nos concursos reais ele dá 92% de
  probabilidade de haver viés, com ponto médio no concurso 1096, longe do corte de 2013. Leia como
  "há sinal", não como "a mudança foi no 1096".
- **Atributos de apostador não pegam o viés de uma dezena específica.** Atraso, dezenas
  "quentes" e "frias" e repetição do concurso anterior entram na regressão logística com o
  mesmo peso para as 60 dezenas, e nenhum deles se destacou nos dados reais.
- **Dois tipos de viés continuam difíceis:** o que cresce aos poucos (cerca de 10% de poder em
  todos os modelos) e o que existe só nos últimos ~500 concursos (8% nas contagens, 15% no
  `bayes_ponto`).

**Curva de poder** ([`reports/poder.md`](megasena/megasena-learning/reports/poder.md), 300
históricos por linha): quanto viés numa dezena é preciso para que o modelo o veja.

| Viés da dezena | `bayes_ponto`, desde o concurso 1 | Contagem, desde o concurso 1 | `bayes_ponto`, de um concurso desconhecido em diante | Contagem, de um concurso desconhecido em diante |
|---|---|---|---|---|
| 11% | 5% | 11% | 3% | 10% |
| 12% | 30% | 33% | 12% | 14% |
| 13% | **86%** | 68% | 39% | 25% |
| 14% | 99% | **93%** | 68% | 42% |
| 15% | 100% | 99% | **83%** | 57% |

- **Viés grande, o `bayes_ponto` ganha:** 80% de poder com 13% desde o início (a contagem
  precisa de 14%) e, pela primeira vez, com ponto de mudança desconhecido (15%; nenhuma
  contagem chega lá).
- **Viés pequeno, ele perde um pouco:** com 11% a 12%, a hipótese "sem viés" (metade do prior)
  puxa as previsões para 10% e o poder fica igual ou abaixo do da contagem. Com 11%, fica abaixo
  até dos 5% de alarme falso: o estimador é conservador.
- **O achado real (a dezena 10, com 11,8%) fica justamente nessa faixa:** nenhum modelo teria
  mais de ~30% de chance de detectá-lo. Um "não achei viés" no teste confirmatório continuará
  dizendo pouco.
- **Cuidado com a escolha:** os cenários do treino plantam vieses de 13% a 15%, onde o
  `bayes_ponto` brilha. Com vieses do tamanho do achado real, ele empata com a contagem. A regra
  de escolha foi fixada antes e não muda agora, mas o tamanho dos cenários entra no pré-registro
  do HL1.

**Nos concursos reais, por recorte** (modelo escolhido, `bayes_ponto`; p contra os históricos justos):

| Recorte | p | Poder do recorte |
|---|---|---|
| Total (concursos 501–3091) | 0,004 | 50% |
| Desde 2013 (1546–3091) | 0,002 | 53% |
| Mega da Virada (18 concursos) | 0,754 | 19% |

Esses p-valores são **exploratórios**. Com a correção conjunta sobre os 18 testes (6 modelos ×
3 recortes), em [`reports/avaliacao.md`](megasena/megasena-learning/reports/avaliacao.md):

- **Holm (1979):** 5 de 18 resistem (com mais testes, Holm fica mais exigente).
- ***Reality check* de White (2000)**, passo a passo de Romano e Wolf (2005): p = 0,002 para o
  melhor teste (o piso com 500 históricos justos) e **8 de 18** resistem, entre eles o
  `bayes_ponto` no total e desde 2013. Por aproveitar a correlação entre os testes, o *reality
  check* perde menos poder que Holm quando um modelo parecido entra. Nenhum recorte da Virada resiste.
- **Tamanho do efeito (08/12/2026):** o IC 95% do ΔLL por *bootstrap* sobre concursos contém o zero
  nos 12 testes de total e desde 2013, inclusive nos que resistem às correções. Não é contradição: o
  p contra os históricos justos pergunta se um sorteio justo produziria esse ΔLL (num histórico justo
  o modelo quase não se afasta de 10%, e o ΔLL fica muito concentrado); o IC pergunta se, com as
  probabilidades que o modelo deu de fato, o ganho sobre o nulo é seguramente positivo. Exemplo,
  `bayes_1000` no total: ΔLL 2,45e−05, t = 3,9 contra os justos, mas t = 1,1 no *bootstrap*.
  **Há evidência de que as frequências do passado não foram uniformes, não de que o modelo preveja
  melhor que o acaso.**
- **Na prática, nada muda para quem aposta:** as 6 dezenas mais prováveis acertam de 0,594 a
  0,623 por concurso (o `bayes_ponto`, 0,613), contra 0,6 do acaso. A posição média das sorteadas
  no ranking (30,1 a 30,3, contra 30,5) é a mesma informação que a AUC: AUC = (345 − 6 × posição)/324.

O sinal resiste à multiplicidade, mas repete o que deu origem a H1 (as dezenas 10 e 26), nos
mesmos dados: só o teste confirmatório nos concursos novos pode transformá-lo em evidência. A Virada tem pouco poder, e o que a
distingue é o comportamento dos apostadores: ela não acumula e recebe muito mais apostas, o que
afeta a divisão do prêmio, não as dezenas. Se o equipamento ou o procedimento do sorteio da
Virada é diferente, ainda está a verificar.

## Embasamento acadêmico: o que a literatura diz sobre cada escolha

Cada escolha metodológica foi comparada com a literatura em 01/12/2026. As referências estão em
[Referências](#referências), conferidas em catálogos, editoras, RePEc, arXiv ou PubMed Central.

| # | Escolha do projeto | O que a literatura afirma | Situação |
|---|---|---|---|
| 1 | Num sorteio justo, nenhuma regra que escolhe a aposta pelo passado muda a chance | Um "sistema de apostas" não altera a distribuição de um jogo justo (Halmos, 1939, tese orientada por Doob) | ✅ Coerente |
| 2 | Qui-quadrado das frequências corrigido para sorteio **sem reposição** (fator ≈ 0,915) | O qui-quadrado usual não é exato para loterias; o ajuste é (M−1)/(M−m), isto é, multiplicar por 54/59 ≈ 0,915 (Genest, Lockhart e Stephens, 2002; Haigh, 1997) | ✅ Coerente: o fator usado é exatamente 54/59 |
| 3 | Testes de frequência individual e de tempos de espera (atrasos) | Os mesmos dois testes aplicados à loteria britânica, compatível com o acaso (Haigh, 1997) | ✅ Coerente |
| 4 | A escolha dos apostadores afeta o prêmio, não a chance | As escolhas do público estão longe do acaso, e combinações impopulares aumentam o retorno esperado (Haigh, 1997) | ✅ Coerente; justifica a etapa 5 |
| 5 | Avaliação **walk-forward**, nunca k-fold aleatório | Avaliação fora da amostra com origem móvel é mais eficiente e confiável (Tashman, 2000) | ✅ Coerente |
| 6 | Log-loss e Brier contra o nulo de 10%; acurácia só como ilustração | Escore logarítmico e Brier são regras de pontuação **estritamente próprias**, e a acurácia não é (Gneiting e Raftery, 2007) | ✅ Coerente |
| 7 | Estimativa de cada dezena com **shrinkage** beta-binomial (Bayes empírico) | Encolher estimativas individuais para a média do grupo prevê melhor que médias cruas (Efron e Morris, 1975) | ✅ Coerente |
| 8 | p-valor de Monte Carlo = (1 + nº de justos ≥ real) / (1 + nº de justos) | p-valores de permutação ou Monte Carlo não podem ser zero; (b+1)/(m+1) é a forma correta (Phipson e Smyth, 2010) | ✅ Coerente |
| 9 | Poder estimado por simulação com viés plantado | Simular o modelo alternativo é o método indicado quando não há fórmula de poder (Arnold et al., 2011) | ✅ Coerente |
| 10 | Bonferroni e Benjamini-Hochberg nas 60 dezenas e nos 1.770 pares | FDR (Benjamini e Hochberg, 1995); Holm (1979) é uma versão sequencial do Bonferroni, mais poderosa | ✅ Coerente; Holm poderia substituir o Bonferroni |
| 11 | Hipóteses registradas antes do teste; confirmação só em dados novos (3092–3541) | O pré-registro separa predição (confirmatória) de pós-dição (exploratória) (Nosek et al., 2018) | ✅ Coerente |
| 12 | Modelo do palpite escolhido pelo poder nos sintéticos, sem olhar os dados reais | Escolher o melhor modelo nos mesmos dados (*data snooping*) infla o desempenho (White, 2000) | ✅ Coerente na escolha |
| 13 | p-valor de cada modelo e recorte nos dados reais **sem correção conjunta** (6 modelos × 3 recortes) | O teste para "o melhor de vários modelos supera o nulo?" usa a distribuição do **máximo** sob o nulo, o *reality check* (White, 2000) | ✅ **Resolvido em 01/12/2026:** `make avaliar` aplica Holm e o *reality check* (máximo do ΔLL padronizado contra os históricos justos, passo a passo de Romano e Wolf, 2005); hoje 5 de 18 testes resistem a Holm e 8 de 18 ao passo a passo |
| 14 | "Aprendizado de um ponto em diante" com janelas fixas | A detecção de ponto de mudança estima o ponto: CUSUM (Page, 1954), Pettitt (1979), métodos offline (Truong et al., 2020) e Bayesiano online (Adams e MacKay, 2007) | ✅ **Resolvido em 01/12/2026:** variante `bayes_ponto`, média bayesiana sobre os pontos possíveis com prior esparso por dezena (no espírito de Adams e MacKay, 2007, com uma só mudança); poder do aprendizado de um ponto em diante de 20% para 34% |
| 15 | Viés crescente não detectado (cerca de 10% de poder) | Para mudança gradual (*concept drift*), a recomendação são mecanismos de esquecimento, como pesos que decaem com a idade do dado (Gama et al., 2014) | ⚠️ **Lacuna:** falta uma variante de estimação com esquecimento exponencial |
| 16 | Intervalo de confiança do ΔLL reamostrando **concursos**, não dezenas | O *bootstrap* (Efron, 1979) reamostra unidades independentes; as 60 dezenas de um concurso não são (somam 6). Comparar a perda média de duas previsões pela série de diferenças por período é o teste de Diebold e Mariano (1995) | ✅ Coerente: `make avaliar` desde 08/12/2026 |
| 17 | Posição média das sorteadas no ranking como métrica de ordenação | A área sob a curva ROC é a probabilidade de um caso positivo ficar acima de um negativo, a estatística de Wilcoxon (Hanley e McNeil, 1982); com 6 sorteadas entre 60, AUC = (345 − 6 × posição média)/324 | ✅ Coerente: as duas são a mesma medida |

**Resumo:** 16 pontos estão de acordo com a literatura (a divergência 13 e a lacuna 14 foram
resolvidas em 01/12/2026; 16 e 17 entraram em 08/12/2026). Resta uma lacuna (15), na lista de tarefas de
[`CLAUDE.md`](megasena/megasena-learning/CLAUDE.md).

## Estrutura

Dentro de `megasena/megasena-explorer/`:

```
data/raw/            dados originais da Caixa (não editar)
data/processed/      dados limpos, gerados por `make data` / `make atualizar` (não editar)
data/cache/          cache da enumeração (fora do git, refeito por script)
python/src/megasena/ análises, modelos e linha de comando
python/tests/        testes pytest
go/cmd/              megasim (Monte Carlo) e megaenum (todas as combinações)
go/internal/         sorteio, simulação e enumeração, com testes
go/SCHEMA.md         contrato JSON entre Python e Go
reports/             relatórios, hipóteses registradas e regras oficiais
```

Dentro de `megasena/megasena-learning/`:

```
go/cmd/megalearn/    gera históricos sintéticos, atributos, walk-forward e previsão
go/internal/         histórico, atributos, regressão logística e walk-forward, com testes
python/src/megalearn/ treino, avaliação, curva de poder, aprendizado, palpite, estratégias e conferência
reports/             treino.md, avaliacao.md, poder.md, aprendizado.md, treinos.jsonl (evolução) e hipóteses da trilha
registro/            palpites e números do usuário, registrados antes de cada sorteio (só cresce)
docs/                investigações técnicas (ex.: vazamento de memória do NumPy 2.4.1)
```

## Reprodutibilidade

- Todas as simulações usam seed fixa. Todo número citado num relatório sai de um script versionado.
- Os testes reproduzem os números publicados e validam o Go contra as probabilidades exatas.

## Dados

- **Resultados:** planilha oficial da Caixa ("Download de resultados" em <https://loterias.caixa.gov.br/Paginas/Mega-Sena.aspx>), concursos 1 (11/03/1996) a 3091 (26/11/2026). Fica em `data/raw/Mega-Sena-Resultado-Dataset.xlsx`; para trazer concursos novos, veja [Atualizar os resultados da Caixa](#atualizar-os-resultados-da-caixa).
- **API pública do portal de loterias da Caixa:** respostas brutas, uma por concurso, em `data/raw/ordem_sorteio.jsonl`. Dão a ordem de extração das dezenas e completam a planilha com os concursos que ela ainda não tem.

Os dados são da Caixa Econômica Federal e não estão cobertos pela licença deste projeto. "Mega-Sena" é marca da Caixa. Este projeto não tem vínculo com ela.

## Referências

- Adams, R. P.; MacKay, D. J. C. (2007). Bayesian online changepoint detection. arXiv:0710.3742.
- Arnold, B. F.; Hogan, D. R.; Colford, J. M.; Hubbard, A. E. (2011). Simulation methods to estimate design power: an overview for applied research. *BMC Medical Research Methodology*, 11, 94. doi:10.1186/1471-2288-11-94.
- Benjamini, Y.; Hochberg, Y. (1995). Controlling the false discovery rate: a practical and powerful approach to multiple testing. *Journal of the Royal Statistical Society, Series B*, 57(1), 289–300. doi:10.1111/j.2517-6161.1995.tb02031.x.
- Diebold, F. X.; Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253–263.
- Efron, B. (1979). Bootstrap methods: another look at the jackknife. *The Annals of Statistics*, 7(1), 1–26. doi:10.1214/aos/1176344552.
- Efron, B.; Morris, C. (1975). Data analysis using Stein's estimator and its generalizations. *Journal of the American Statistical Association*, 70(350), 311–319. doi:10.1080/01621459.1975.10479864.
- Gama, J.; Žliobaitė, I.; Bifet, A.; Pechenizkiy, M.; Bouchachia, A. (2014). A survey on concept drift adaptation. *ACM Computing Surveys*, 46(4), 44. doi:10.1145/2523813.
- Genest, C.; Lockhart, R. A.; Stephens, M. A. (2002). χ² and the lottery. *Journal of the Royal Statistical Society, Series D (The Statistician)*, 51(2), 243–257.
- Gneiting, T.; Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *Journal of the American Statistical Association*, 102(477), 359–378. doi:10.1198/016214506000001437.
- Haigh, J. (1997). The statistics of the National Lottery. *Journal of the Royal Statistical Society, Series A*, 160(2). doi:10.1111/1467-985X.00056.
- Halmos, P. R. (1939). Invariants of certain stochastic transformations: the mathematical theory of gambling systems. *Duke Mathematical Journal*, 5(2), 461–478. doi:10.1215/S0012-7094-39-00538-7.
- Hanley, J. A.; McNeil, B. J. (1982). The meaning and use of the area under a receiver operating characteristic (ROC) curve. *Radiology*, 143(1), 29–36. doi:10.1148/radiology.143.1.7063747.
- Hansen, P. R. (2005). A test for superior predictive ability. *Journal of Business & Economic Statistics*, 23(4), 365–380. doi:10.1198/073500105000000063.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6, 65–70.
- Nosek, B. A.; Ebersole, C. R.; DeHaven, A. C.; Mellor, D. T. (2018). The preregistration revolution. *Proceedings of the National Academy of Sciences*, 115(11), 2600–2606. doi:10.1073/pnas.1708274114.
- Page, E. S. (1954). Continuous inspection schemes. *Biometrika*, 41(1–2), 100–115. doi:10.1093/biomet/41.1-2.100.
- Pettitt, A. N. (1979). A non-parametric approach to the change-point problem. *Journal of the Royal Statistical Society, Series C (Applied Statistics)*, 28(2), 126–135. doi:10.2307/2346729.
- Phipson, B.; Smyth, G. K. (2010). Permutation p-values should never be zero: calculating exact p-values when permutations are randomly drawn. *Statistical Applications in Genetics and Molecular Biology*, 9(1), 39. doi:10.2202/1544-6115.1585.
- Romano, J. P.; Wolf, M. (2005). Stepwise multiple testing as formalized data snooping. *Econometrica*, 73(4), 1237–1282. doi:10.1111/j.1468-0262.2005.00615.x.
- Tashman, L. J. (2000). Out-of-sample tests of forecasting accuracy: an analysis and review. *International Journal of Forecasting*, 16(4), 437–450.
- Truong, C.; Oudre, L.; Vayatis, N. (2020). Selective review of offline change point detection methods. *Signal Processing*, 167, 107299. doi:10.1016/j.sigpro.2019.107299.
- White, H. (2000). A reality check for data snooping. *Econometrica*, 68(5), 1097–1126. doi:10.1111/1468-0262.00152.

**Notas de conferência:**
- **Haigh (1997) e Halmos (1939):** só foi possível ler o resumo ou os metadados; as páginas do Haigh não foram confirmadas.
- **Page (1954):** algumas listas dão 100–114; o registro com o DOI dá 100–115.
- **Hansen (2005) e Romano e Wolf (2005):** incluídas em 01/12/2026 com o *reality check*; volume, páginas e DOI citados de memória, a conferir.
- **Diebold e Mariano (1995), Efron (1979), Hanley e McNeil (1982):** conferidas em 08/12/2026 no RePEc/EconPapers, no Project Euclid e no PubMed; o DOI do Diebold e Mariano não foi encontrado e ficou de fora.
- **Gelman e Loken ("jardim dos caminhos que se bifurcam"):** não foi incluído por não ter sido possível conferir a versão publicada.

## Licença e citação

Copyright 2026 Jac Abreu. Licenciado sob a [Apache License, Version 2.0](LICENSE).

Você pode usar, estudar, modificar e redistribuir este trabalho, inclusive comercialmente, desde que:

1. mantenha os arquivos [`LICENSE`](LICENSE) e [`NOTICE`](NOTICE) e os avisos de autoria;
2. **cite a autora** (Jac Abreu) e o repositório original;
3. indique de forma clara, nos arquivos alterados, que eles foram modificados.

Para citar em trabalhos acadêmicos ou textos:

> Abreu, Jac. *Mega-Sena Explorer: estudo estatístico do histórico da Mega-Sena.* 2026.
> Disponível em: <https://github.com/JacAbreu/independent-events-simulation>.

O software é fornecido "no estado em que se encontra", sem garantias de qualquer tipo (seção 7 da licença).
