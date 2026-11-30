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
- **Enumeração completa** (`go/cmd/megaenum`): cada uma das 50.063.860 combinações conferida contra todo o histórico em ~4 s, usando ~30 MB de RAM.

## Requisitos

- Python ≥ 3.12, com numpy, pandas, scipy, openpyxl e matplotlib (versões travadas em `python/requirements.lock`)
- Go ≥ 1.27 (só a biblioteca padrão)
- ~250 MB livres em disco para o cache da enumeração (`data/cache/`, fora do git)

## Instalação

O projeto fica em [`megasena/megasena-explorer/`](megasena/megasena-explorer/). Todos os
comandos abaixo rodam a partir dessa pasta.

```bash
cd megasena/megasena-explorer
python -m venv ~/python-environment/venv
~/python-environment/venv/bin/pip install -r python/requirements.lock
~/python-environment/venv/bin/pip install -e "python/[dev]"
make go          # compila go/bin/megasim e go/bin/megaenum
make test        # testes Python e Go
```

O `Makefile` usa `~/python-environment/venv/bin/python`. Para outro interpretador: `make PY=/caminho/python test`.

## Uso

Os comandos abaixo analisam só os concursos **1 a 3091**. Os concursos 3092 a 3541 estão
reservados para o teste confirmatório da hipótese H1.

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

Relatórios gerados por script:

```bash
make data     # data/processed/ a partir de data/raw/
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
data/processed/      dados limpos, gerados por `make data`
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

- **Resultados:** planilha oficial da Caixa ("Download de resultados" em <https://loterias.caixa.gov.br/Paginas/Mega-Sena.aspx>), concursos 1 (11/03/1996) a 3091 (26/11/2026).
- **Ordem de extração:** API pública do portal de loterias da Caixa.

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
