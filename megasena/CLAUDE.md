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
  - Gerenciar com `uv` e `pyproject.toml`. Pacote em `python/src/megasena/`.
  - Bibliotecas: pandas, numpy, scipy, statsmodels, ruptures (ponto de mudança), matplotlib/plotly, pyarrow, pytest.
- **Go** (`go/`): motor de simulação Monte Carlo de alto desempenho (etapa 4).
  - CLI única (`go/cmd/megasim`) que lê um arquivo de configuração JSON, roda em paralelo com goroutines e grava resultados em Parquet ou CSV.
  - RNG: `math/rand/v2` (PCG), **um gerador por worker** com seed derivada da seed mestre e do índice do worker, para o resultado ser reproduzível independentemente do número de threads.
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
- Concursos 1–1545 (até 09/11/2013): compatíveis com o acaso (qui² 57,5, p simulado 0,36).
- Concursos 1546–3091: qui² 99,9, p simulado < 0,0002.
- Spearman entre as frequências das duas metades: 0,01 (sem relação). Spearman entre 1546–2318 e 2319–3091: 0,52 (p ≈ 2e−5). A dezena 10 sai em ~13% dos concursos nos dois trechos.
- Estratégia "6 dezenas mais frequentes até o concurso t" (de t=501 em diante): 0,606 acerto médio por concurso, contra 0,600 ao acaso. As "6 frias" deram 0,575.
- **Cuidado:** o corte em 2013 foi escolhido depois de ver os dados (post hoc). A hipótese H1 ("existe um viés persistente de frequência a partir de um ponto de mudança por volta de 2013") precisa de confirmação na etapa 3.

## Roteiro

### Etapa 0: estruturar o repositório
- Os scripts de `analises_iniciais/` usam caminhos relativos antigos (`mega.xlsx`, `megasena_limpo.csv` no diretório corrente). Ajustar os caminhos na migração.
- Criar o pacote Python com `uv`, migrar a lógica de `analises_iniciais/` para módulos, e escrever testes pytest que reproduzam os números da etapa 2 citados acima.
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
