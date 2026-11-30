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
- **Enumeração completa** (`go/cmd/megaenum`): cada uma das 50.063.860 combinações conferida contra todo o histórico em ~4 s, usando ~30 MB de RAM. O mesmo binário calcula as probabilidades exatas no cenário com viés.

## Requisitos

- Python ≥ 3.12 com o módulo `venv` (no Debian/Ubuntu: `sudo apt install python3-venv`)
- Go ≥ 1.27 (<https://go.dev/dl>); usa só a biblioteca padrão
- `make` e conexão com a internet na primeira instalação
- ~250 MB livres em disco para o cache da enumeração (`data/cache/`, fora do git)

## Preparação do ambiente

O projeto fica em [`megasena/megasena-explorer/`](megasena/megasena-explorer/). Todos os
comandos deste README rodam a partir dessa pasta.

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

**3. Conferir:**

```bash
python -m megasena.prob 3 14 15 32 47 59
make test-fast   # testes rápidos (~40 s); `make test` roda todos, incluindo Go
```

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

Só as análises da aposta, sem baixar nada nem mexer em relatórios:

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

Dados e relatórios, um de cada vez:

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

## Reprodutibilidade

- Todas as simulações usam seed fixa. Todo número citado num relatório sai de um script versionado.
- Os testes reproduzem os números publicados e validam o Go contra as probabilidades exatas.

## Dados

- **Resultados:** planilha oficial da Caixa ("Download de resultados" em <https://loterias.caixa.gov.br/Paginas/Mega-Sena.aspx>), concursos 1 (11/03/1996) a 3091 (26/11/2026). Fica em `data/raw/Mega-Sena-Resultado-Dataset.xlsx`; para trazer concursos novos, veja [Atualizar os resultados da Caixa](#atualizar-os-resultados-da-caixa).
- **API pública do portal de loterias da Caixa:** respostas brutas, uma por concurso, em `data/raw/ordem_sorteio.jsonl`. Dão a ordem de extração das dezenas e completam a planilha com os concursos que ela ainda não tem.

Os dados são da Caixa Econômica Federal e não estão cobertos pela licença deste projeto. "Mega-Sena" é marca da Caixa. Este projeto não tem vínculo com ela.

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
