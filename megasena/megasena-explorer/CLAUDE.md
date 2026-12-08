# Mega-Sena Explorer — exploração de dados e probabilidades

## Objetivo

Projeto de estudo estatístico do histórico da Mega-Sena. O objetivo é **entender padrões, testar a aleatoriedade dos sorteios, simular cenários e calcular probabilidades**, não prever resultados.

Princípios que valem para todo o projeto:

- **Nada de "previsão de números".** Todo modelo preditivo é avaliado contra o modelo nulo ("cada dezena tem 10% de chance por concurso"), e a conclusão esperada é que ele não supera o nulo. Se superar, isso é um achado de auditoria a investigar, não uma estratégia de aposta.
- **Sempre comparar observado com teórico.** Toda métrica descritiva vem acompanhada do valor exato (combinatória) ou simulado (Monte Carlo) sob a hipótese de sorteio uniforme.
- **Rigor contra falsos positivos.** Corrigir para testes múltiplos (Bonferroni e Benjamini-Hochberg). Separar análise exploratória de confirmatória. Hipóteses que surgiram olhando os dados precisam de validação fora da amostra. Registrar em `reports/hipoteses.md` cada hipótese com a data em que foi formulada e o teste planejado **antes** de rodá-lo.
- **Reprodutibilidade.** Seeds fixas em toda simulação, versões das dependências travadas, e todo número citado num relatório deve ser gerado por um script versionado.

## Arquitetura híbrida

- **Python** (`python/`): ingestão, limpeza, estatística descritiva, testes de hipótese, modelos, gráficos e painel (etapas 1–3, 5 e 6).
  - `pyproject.toml` em `python/`, pacote em `python/src/megasena/`, instalado em modo editável (`pip install -e python/`) no venv `~/python-environment/venv` (escolha do usuário; venv compartilhado, sem `uv`). Versões travadas em `python/requirements.lock` (`make lock`, que faz `pip freeze` do venv inteiro). Ambiente novo: `make setup` (cria o venv, instala com o lock como restrição, compila o Go; `VENV=` para outra pasta).
  - Bibliotecas: pandas, numpy, scipy, statsmodels, ruptures (ponto de mudança), matplotlib/plotly, pyarrow, pytest.
- **Go** (`go/`): motor de simulação Monte Carlo de alto desempenho (etapa 4).
  - CLI única (`go/cmd/megasim`) que lê um arquivo de configuração JSON, roda em paralelo com goroutines e grava resultados em Parquet ou CSV.
  - RNG: `math/rand/v2` (PCG), **um gerador por unidade de trabalho** (blocos fixos de 262.144 concursos, ou uma rodada inteira nas estratégias com estado), com seed derivada da seed mestre e do índice da unidade. Os workers só escolhem a ordem das unidades, então o resultado é idêntico com qualquer número de threads. (A versão original, "um gerador por worker", faria o resultado depender do número de threads.)
  - Sorteio de 6 entre 60 por Fisher-Yates parcial (ou bitmask de 64 bits para conferir acertos).
  - Bibliotecas: só a stdlib mais Gonum se precisar; Parquet via `github.com/parquet-go/parquet-go` (ou CSV, se mais simples).
- **Contrato entre as duas partes:** o Python gera o JSON de configuração do cenário, chama o binário Go e lê a saída. Documentar o esquema em `go/SCHEMA.md`. Os testes de integração validam o Go contra probabilidades exatas (ex.: P(quadra) com aposta simples = 1/2.332,35) com tolerância estatística.

Estrutura alvo:

```
data/raw/          planilha original da Caixa (não editar)
data/processed/    CSV/Parquet limpos, gerados por script
analises_iniciais/ scripts exploratórios da etapa 1–2 (referência; migrar para o pacote)
python/src/megasena/  io.py, theory.py (probabilidades exatas), descriptive.py, tests.py, ...
python/tests/
go/cmd/megasim/, go/internal/...
reports/           relatórios em Markdown/HTML por etapa, hipoteses.md
```

Convenções: identificadores de código em inglês; comentários, docstrings, relatórios e mensagens de commit em português.

## Dados

- Fonte oficial: Caixa, página de resultados da Mega-Sena, link "Download de resultados" em https://loterias.caixa.gov.br/Paginas/Mega-Sena.aspx (planilha .xlsx). Alternativa só com as dezenas: https://valorfinal.com.br/dados/loteria-megasena (CSV, CC BY 4.0).
- Arquivo atual: `data/raw/Mega-Sena-Resultado-Dataset.xlsx`, aba `MEGA SENA`, **3.091 concursos, do nº 1 (11/03/1996) ao nº 3091 (26/11/2026)**.
- Colunas: `Concurso`, `Data do Sorteio` (dd/mm/aaaa), `Bola1`..`Bola6`, `Ganhadores 6/5/4 acertos`, `Cidade / UF`, `Rateio 6/5/4 acertos`, `Acumulado 6 acertos`, `Arrecadação Total`, `Estimativa prêmio`, `Acumulado Sorteio Especial Mega da Virada`, `Observação`.
- Valores monetários vêm como texto `"R$1.234,56"`. A conversão já está em `analises_iniciais/01_limpeza.py`.
- **Limitação:** as bolas estão em ordem crescente, não na ordem de extração. Não dá para analisar a ordem do sorteio.
- Validação já feita: nenhum concurso faltando ou duplicado, todas as dezenas entre 1 e 60 e distintas, datas em ordem, nenhuma combinação repetida.
- Mega da Virada: 18 concursos identificados (31/12 de 2008 a 2024, e 01/01/2026 para a edição 2025). Concursos: 1035, 1140, 1245, 1350, 1455, 1560, 1665, 1775, 1890, 2000, 2110, 2220, 2330, 2440, 2550, 2670, 2810, 2955. Tratar como subgrupo, porque a arrecadação e o comportamento dos apostadores são muito diferentes.
- O dia da semana dos sorteios mudou ao longo do tempo (há sorteios de segunda a domingo). Verificar as mudanças de calendário e de local/equipamento de sorteio em comunicados oficiais da Caixa antes de interpretar pontos de mudança.
- `data/processed/megasena_limpo.csv` já tem colunas `d1..d6` (dezenas ordenadas), `data`, `virada`, `dia_semana` e valores numéricos.
- Atualização (2026-11-30): `make atualizar` (`megasena.atualizar`) tenta a planilha oficial (endpoint `servicebus2.caixa.gov.br/portaldeloterias/api/resultados/download?modalidade=Mega-Sena`, do JS do portal; em 2026-11-30 respondia 404 "documento não encontrado") e só a troca se validar e repetir os concursos antigos; depois baixa da API por concurso o que falta em `data/raw/ordem_sorteio.jsonl` (o mesmo arquivo da ordem de extração, respostas brutas). `io.load_sources` = planilha + concursos da API posteriores a ela (coluna `fonte`), no formato da planilha; conferido nos 3.091 concursos: todas as colunas batem (`test_api_matches_spreadsheet`). Divergência entre as fontes interrompe o `make data`. Os testes de `test_io.py` valem para qualquer nº de concursos ≥ 3091.
- Período (2026-11-30): `megasena.periodo` decide até onde as análises vão. Padrão 1–3091; `--tudo` em prob/todas/preditiva/repetidas/virada/ordem/geral/apostas (ou `MEGASENA_PERIODO=tudo`, `make ... PERIODO=tudo`) vai até o último concurso, com aviso. Filtrar sempre com `periodo.filtrar(df)`, nunca com `<= 3091` solto. Relatórios das etapas 3/4 e `preditiva.validate` ficam fixos em 3091. `prob._bias_weights` tem o último concurso na chave do cache. `todas.prune` mantém só a tabela de 1–3091 e a atual (200 MB cada). Testes forçam o modo padrão (fixture autouse no conftest). `python -m megasena.h1` (`make h1`) roda o teste confirmatório registrado; resultado só com B completo, `--parcial` exploratório.
- `make tudo DEZENAS="..."` = atualizar → relatorios (report + sim) → geral (para no primeiro erro; regrava `data/` e `reports/`, versionados). O histórico que as análises leem é `data/processed/megasena_limpo.csv`, gerado de `data/raw/` (planilha + `ordem_sorteio.jsonl`); nunca editar à mão.

## Referência teórica (sorteio uniforme de 6 entre 60)

Total de combinações: C(60,6) = 50.063.860.

| Grandeza | Valor exato |
|---|---|
| P(dezena específica num concurso) | 10% |
| P(sena), aposta simples | 1 / 50.063.860 |
| P(quina), aposta simples | 1 / 154.518 |
| P(quadra), aposta simples | 1 / 2.332,35 |
| Ímpares: 0,1,2,3,4,5,6 | 1,19% · 8,54% · 23,81% · 32,93% · 23,81% · 8,54% · 1,19% |
| Soma das dezenas | média 183, DP 40,58, mediana 183; 50% entre 155 e 211; 90% entre 116 e 250 |
| ≥1 par de consecutivos | 1 − C(55,6)/C(60,6) = 42,09% |
| ≥1 dezena repetida do concurso anterior | 1 − C(54,6)/C(60,6) = 48,41% |
| Intervalo até a dezena voltar | geométrica p=0,1: média 10, mediana 7, P(≥30) = 0,9^29 = 4,71% |

## Resultados das etapas 1–2 (já feitas, scripts em `analises_iniciais/`)

Batem com a teoria (sem diferença significativa):

- Ímpares: 3/3 observado em 30,8% (p=0,20). Baixos (1–30): p=0,30.
- Soma: média 183,03, DP 39,94; distância KS 0,011 (crítico a 5%: 0,024).
- Consecutivos: 42,03% observado (p=0,94).
- Repetição do concurso anterior: 51,9% sem repetição contra 51,6% teórico (p=0,065). Curiosidade: os concursos 308 e 309 tiveram 5 dezenas em comum.
- Atrasos: média 9,97, mediana 7, 4,73% ≥30. O recorde é 109. Hoje a mais atrasada é a 26 (44 concursos).

**Achado em aberto: frequência das dezenas**

- Total: a dezena 10 saiu 365 vezes (p̂ = 11,81%, IC95% 10,67–12,95%, z=+3,35) e a 26 saiu 250 vezes (8,09%, z=−3,54). Esperado: 309,1. Qui-quadrado 84,3, p simulado ≈ 0,004. A amplitude máx−mín de 115 ficou acima de 99,7% das simulações nulas. Limiar de Bonferroni para 60 dezenas: |z| > 3,34.
- Concursos 1–1545 (até 06/11/2013): compatíveis com o acaso (qui² 57,5, p ≈ 0,34; o 0,36 citado antes era variação de Monte Carlo).
- Qui² das frequências: o p de `scipy.stats.chisquare` (0,017 no total) é conservador, porque a variância de cada contagem é Np(1−p) e as 60 somam 6N. Corrigindo pelo fator 0,915 (`theory.chi2_scale`), o p bate com o simulado (0,004).
- Concursos 1546–3091: qui² 99,9, p simulado < 0,0002.
- Spearman entre as frequências das duas metades: 0,01 (sem relação). Spearman entre 1546–2318 e 2319–3091: 0,52 (p ≈ 2e−5). A dezena 10 sai em ~13% dos concursos nos dois trechos.
- Estratégia "6 dezenas mais frequentes até o concurso t" (de t=501 em diante): 0,602 acerto médio por concurso, contra 0,600 ao acaso. As "6 frias" deram 0,574. Há empate na fronteira em 36% dos concursos, então o resultado usa o valor esperado sob desempate aleatório; o 0,606/0,575 antigo dependia do desempate do `argsort`.
- **Cuidado:** o corte em 2013 foi escolhido depois de ver os dados (post hoc). A hipótese H1 ("existe um viés persistente de frequência a partir de um ponto de mudança por volta de 2013") precisa de confirmação na etapa 3.

## Resultados da etapa 3 (2026-11-27, `reports/etapa3.md`, gerado por `make report`)

- Teste binomial exato: no histórico inteiro só a 26 passa por Bonferroni (p ajustado 0,019); a 10 passa só por BH. Em 1546–3091, a 10 passa (z 4,10).
- Ponto de mudança: nada por dezena após BH; o multivariado dá p = 0,047 em 1738 (2015), não em 1546. A 26 é baixa desde sempre (sem mudança).
- Walk-forward: a janela móvel não ganha do nulo; a expansível ganha 1e−5 nats por célula (p = 0,006), tudo vindo da 26 e da 10.
- H2 (pares): o global rejeita no limite (p = 0,047), explicado pelas marginais (condicional p = 0,63). H3 (serial): não rejeitada.
- **Teste confirmatório de H1 congelado:** estatística S nos concursos 3092–3541 (M = 450, ver `reports/hipoteses.md`). Não rodar nenhuma análise nesses concursos antes do teste.

## Resultados da etapa 4 (2026-11-27, `reports/etapa4.md` e `reports/benchmark.md`, gerados por `make sim`)

- Motor `go/bin/megasim` (contrato em `go/SCHEMA.md`, ponte `megasena.megasim`). Validado contra o exato com 10⁹ sorteios (maior |z| 2,20 em 15 células) e contra o NumPy; resultado idêntico com 1, 3 e 8 workers.
- Desempenho: NumPy 2,0 milhões de sorteios/s; Go 25 milhões/s com 1 worker e 78 milhões/s com 8.
- `megasena.weighted`: probabilidade **exata** no modelo ponderado (Plackett-Luce, soma sobre as 720 ordens), viável para quina e sena e para a quadra até ~300 mil conjuntos.
- Viés hipotético (médias a posteriori de 1546–3091): a melhor aposta simples possível teria sena 1,74× mais provável (1 em 28,7 milhões); entre apostas aleatórias o fator médio é 1,00.
- Carreiras: no mundo justo, quentes, frias e aleatória empatam (0,600). No mundo com viés, as quentes dão 0,630.
- `python -m megasena.prob <dezenas> [--vies]`: chances exatas, conferência por simulação (Go se disponível), lista dos sorteios até 3091 com 4, 5 ou 6 dezenas em comum com a aposta e quais são elas (`--historico` mostra só isso; `--todas` não trunca as quadras), comparação com o acaso, `--concurso N` para usar um resultado real, e cenário hipotético com viés. Combinações já sorteadas dentro da aposta são detectadas e excluídas do histórico.
- `python -m megasena.repetidas --faixa 2|3|4|5`: pares/ternos/quadras/quinas que mais saíram até 3091, com os concursos, contra 200 históricos justos (seed 20261128). Exploratório (2026-11-28): o campeão é normal em todas as faixas (quadra: 4 vezes, 5 empatadas), mas haver 5 quadras com 4 vezes é incomum (média 1,5; p ≈ 0,02 no nulo uniforme e ≈ 0,04 condicional às frequências, via `swap_chain`). Post hoc, entre ~8 olhadas; não registrado como hipótese.
- `python -m megasena.apostas escolher|quadras|avaliar` (2026-11-30, exploratório): conjuntos de apostas de 6 dezenas. Sena exata (justa = n/C(60,6) para apostas distintas; com viés = soma de `weighted.p_hits`, eventos disjuntos) e P(alguma aposta faz 4+/5+) por simulação (2 mi, seeds 0/1, mesmos sorteios para todos os conjuntos, blocos de 20 mil). Achados: ancorar nas 5 quadras campeãs piora a chance de prêmio (1 em 129–166 contra 1 em 117 das aleatórias); concentrar nas dezenas pesadas (C) dá a melhor sena hipotética (1 em 1,44 mi) e a pior chance de prêmio (1 em 431). `escolher` (seed 20261130: sobreposição ≤ 2, ≤ 2 dezenas até 31, sem 3 consecutivas, gulosa pela sena com viés) empata com as aleatórias no justo (1 em 116) e tem sena hipotética 1 em 1,75 mi. ~11 s, ~210 MB. Desde 2026-12-08, `escolher --dezenas K` (6 a 15; no máx. K // 3 dezenas até 31, 2 mil candidatas, sena com viés = soma das C(K,6) combinações) e `--saida ARQ` (uma aposta por linha, cabeçalho com #); com K = 6 o resultado é o mesmo de antes. Bolão de R$ 1.008: 2 de 9 dão quadra ou + 1 em 150, 168 simples 1 em 14, mesma sena (1 em 298 mil).
- `python -m megasena.virada`: Mega da Virada (exploratório, 2026-11-28). Sorteio: nenhuma de 8 estatísticas foge do acaso (menor q BH = 1,00), mas com 18 edições só um viés enorme (~43% em vez de 10%) seria detectável. Apostadores: índice de popularidade (ganhadores 6 ou 5 ÷ ganhadores 4, relativo ao teórico); 2110 (05 10 12 18 25 33) foi a combinação mais jogada (índice da sena 3,67, 52 ganhadores).
- `python -m megasena.preditiva [dezenas] [--validar]` (ou `prob --bayes`): modelo M4 pré-registrado em `reports/hipoteses.md` (média bayesiana M0 justo × M1 ponto de mudança + Dirichlet/Plackett-Luce). Calibrado em históricos justos, mas conservador (detecta o viés de H1 em 20%). Dados reais: P(justo) 0,5 → 0,35 (0,9 → 0,83; 0,99 → 0,98); fator da sena para apostas típicas ≈ 0,96–0,99.
- `python -m megasena.todas [dezenas]`: as 50.063.860 combinações conferidas contra 1–3091 (motor `go/bin/megaenum`, ~4 s, ~30 MB de RAM; contrato em `go/SCHEMA.md`). A tabela (4 bytes por combinação, 200 MB) fica em cache no disco em `data/cache/` (fora do git, chave = hash dos sorteios); consultar uma combinação lê 4 bytes. Distribuição de quadras/quinas/ternos com a forma do acaso (esperado exato, multinomial); máximo de 11 quadras (13 combinações) e 4 quinas (14 36 46 53 55 60). Redis foi avaliado e descartado: guarda tudo na RAM, o oposto do que se quer com pouca memória. Com `--vies`: chance exata de sena das 50 milhões de combinações no cenário hipotético de `prob --vies` (`megaenum -vies`, ~6 s, ~5 MB; Σ P = 1 conferido). Fator de 0,571 a 1,772 (mediana 0,99; 47% acima de 1); a mais favorecida é a das 6 dezenas mais pesadas (10 27 35 38 46 53, 1 em 28,2 milhões), agora confirmado por varredura completa. O 1,74 da etapa 4 difere só pela seed da calibração dos pesos (4004 × 20261127). `power.calibrate_weights` roda em blocos (mesmos números, pico de RAM de ~420 para ~140 MB). `power.gumbel_weighted_draws` também em blocos de 10 mil (mesmos números e mesmo estado do gerador; pico do `make test` de 3 GB para ~550 MB).
- Regras oficiais da Caixa (consultadas em 2026-11-28) em `reports/regras_caixa.md`; `theory.prize_counts` confere com a tabela de prêmios por aposta.
- Ordem de extração: `python -m megasena.ordem baixar|conferir|analisar` (API do portal da Caixa → `data/raw/ordem_sorteio.jsonl`, só até 3091). H5 pré-registrada; poder ≈ 2,5% contra um viés do tamanho de H1 (serve para conferir os dados, não para testar H1). Resultado: não rejeita (p = 0,22). Exploratório: em 1–1139 as posições são uniformes demais (p inferior 0,004); a ordem antiga da API pode não ser a ordem real de extração, a esclarecer antes de usá-la. Equipamento: segundo a Wikipédia (sem referência, a confirmar), dois globos com reposição até 2009 e globo único desde o concurso 1140. Desempenho (2026-11-30): estatísticas das permutações com `bincount` e Spearman próprio, 19 s → 6,5 s, saída idêntica (as permutações continuam do NumPy para não mudar o p registrado; portar para o Go trocaria o gerador).
- `python -m megasena.geral <dezenas> [--resumo]` (`make geral DEZENAS=...`): roda prob --vies, todas --vies, preditiva, repetidas, virada e ordem analisar num processo, um de cada vez, e termina com a VISÃO GERAL (números vindos do `resumo` que cada `main` preenche, sem recalcular). ~12 s, pico ~240 MB.
- Go no lugar do Python (2026-11-30): `megaenum -acertos` (Plackett-Luce exato por aposta, DP nos 64 subconjuntos, em paralelo) substitui o laço de 720 ordens em `weighted.p_hits_many`, usado por `prob --vies` e `preditiva`: preditiva 7 s → 2 s e já inclui a quadra (antes ~6 min); `prob --vies` faz exato até 20 dezenas (antes simulava a quadra acima de 300 mil conjuntos). Mesmos números do Python (rtol 1e-12). O que tem sorteio aleatório registrado (calibração dos pesos, H5, simulações da etapa 3) fica no Python para não mudar resultados publicados. Picos de RAM corrigidos: `virada` 1,8 GB → 230 MB (simulação em blocos) e `weighted.set_probabilities` 695 → 200 MB (blocos de 500); resultados idênticos bit a bit.

## Roteiro

### Etapa 0: estruturar o repositório
- Os scripts de `analises_iniciais/` usam caminhos relativos antigos (`mega.xlsx`, `megasena_limpo.csv` no diretório corrente). Ajustar os caminhos na migração.
- Criar o pacote Python, migrar a lógica de `analises_iniciais/` para módulos, e escrever testes pytest que reproduzam os números da etapa 2 citados acima.
- `theory.py` com todas as probabilidades exatas (combinatória e DP para a distribuição da soma), testadas.
- Inicializar `go mod`, Makefile ou justfile com alvos `data`, `test`, `sim`, `report`.
- Criar `reports/hipoteses.md` e registrar H1 antes da etapa 3.

### Etapa 3: testes de aleatoriedade (confirmatória)
- **p̂ por dezena** com IC (Wilson), z-score e correção Bonferroni/BH.
- **Ponto de mudança** sem escolha manual: CUSUM e Pettitt por dezena, e um teste multivariado (ruptures sobre a série de indicadores 60-dimensional, ou estatística qui² em janela com permutação). Verificar se surge algo perto do concurso ~1546.
- **Validação fora da amostra de H1:** estimar frequências num período e testar no seguinte, em janelas deslizantes (walk-forward). Avaliar com **Brier score e log-loss** contra o modelo nulo de 10%, mais curva de calibração. Incluir uma matriz de confusão (com limiar) só como ilustração do paradoxo da acurácia (taxa base 10%).
- **Estimativa bayesiana** beta-binomial do p de cada dezena (shrinkage), por período.
- **Pares:** coocorrência dos 1.770 pares contra o esperado (hipergeométrico), com BH. Também trincas, se o poder estatístico permitir.
- **Dependência serial:** autocorrelação por dezena, teste de sequências (runs), repetição entre concursos consecutivos.
- **Análise de poder:** quantos concursos seriam necessários para detectar um viés de 10% → 12% e de 10% → 13%, com e sem Bonferroni.
- Saída: `reports/etapa3.md` com tabelas e gráficos, deixando explícito o que é confirmatório e o que é exploratório.

### Etapa 4: motor de simulação Monte Carlo (Go)
- Cenários configuráveis por JSON: número de concursos, número de apostas, dezenas por aposta, estratégia de escolha (aleatória, fixa, "quentes", "frias", desdobramento), seed.
- Saídas: distribuição de acertos por faixa, retorno simulado e intervalos.
- Validar contra as probabilidades exatas do `theory.py`. Fazer benchmark comparando Go com uma versão NumPy equivalente, e registrar os tempos em `reports/benchmark.md`.
- Cenário extra: simular sorteios **com** o viés estimado na etapa 3 para medir quanto ele alteraria as probabilidades e o valor esperado.

### Etapa 5: valor esperado e comportamento dos apostadores
- **Antes** de calcular valor esperado, verificar no site oficial da Caixa as regras **atuais**: preço da aposta, quantidade de dezenas permitida por aposta e percentuais de rateio de cada faixa. Não usar valores de memória.
- Valor esperado por concurso em função do acumulado e da arrecadação, incluindo o efeito de divisão do prêmio (número esperado de ganhadores dado o volume de apostas).
- Popularidade das combinações: modelar o número de ganhadores da quina e da quadra (Poisson ou binomial negativa, com offset de log da arrecadação ou do número estimado de apostas) em função das características do sorteio: quantidade de dezenas ≤31 (datas), sequências, múltiplos de 5 e 10, padrões geométricos no volante.

### Etapa 6: painel interativo
- Painel HTML (Plotly ou similar, autocontido) com: frequências e atrasos observado × teórico, distribuições (soma, ímpares, consecutivos), resultados dos testes da etapa 3, simulador de cenários alimentado por saídas pré-geradas do Go, e valor esperado.

## Forma de trabalhar

- Ao fim de cada etapa, parar e apresentar um resumo curto (achados, números-chave, dúvidas) antes de seguir para a próxima.
- Não inventar fatos sobre regras da loteria, equipamentos ou eventos históricos. Pesquisar em fonte oficial ou marcar como "a verificar".
- Para atualizar os dados, baixar a planilha nova da Caixa para `data/raw/` e rodar o pipeline. Nunca editar arquivos de `data/processed/` à mão.
