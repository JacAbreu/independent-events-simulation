# Registro de hipóteses

Regra do projeto: cada hipótese é registrada aqui, com data e teste planejado,
**antes** de rodar o teste. Mudanças no plano depois do registro são feitas por
adendo datado, nunca editando o texto original.

---

## H1 — viés persistente de frequência a partir de um ponto de mudança (~2013)

- **Formulada:** durante as etapas 1–2 (exploratórias), antes da criação deste
  repositório; data exata não registrada.
- **Registrada aqui:** 2026-11-27, com os dados até o concurso 3091 (26/11/2026).
- **Estado:** aberta. Nenhum teste confirmatório foi rodado.

### Enunciado

A partir de um ponto de mudança por volta do concurso 1546 (09/11/2013), as
probabilidades de cada dezena deixaram de ser iguais a 10%, e o desvio é
**persistente**: as dezenas acima (abaixo) do esperado num trecho continuam
acima (abaixo) no trecho seguinte.

H0: todo concurso é um sorteio uniforme de 6 entre 60, independente dos demais.

### Como a hipótese surgiu (histórico exploratório, para calibrar a evidência)

Tudo abaixo foi feito olhando os concursos 1–3091, o que torna esses dados
inválidos para confirmar H1:

- Qui² das 60 frequências no total (84,3), por eras de 5 anos (6 blocos), por
  metades (corte em 1545, que é ⌊3091/2⌋), em janelas de 400 concursos e em
  quartos da segunda metade.
- z por dezena: a 10 (z = +3,35) e a 26 (z = −3,54) passam do limiar de
  Bonferroni (|z| > 3,34), a 10 por margem mínima.
- Spearman entre as frequências das metades (0,01) e entre os quartos
  1546–2318 × 2319–3091 (0,52, p ≈ 2e−5). Este último é o principal indício
  de persistência, mas os dois trechos foram escolhidos depois de ver os dados.
- Estratégias "6 quentes" e "6 frias" (0,606 e 0,575 acertos por concurso,
  contra 0,600). Nenhuma é significativa (erro-padrão ≈ 0,014), e o 0,606 depende
  do critério de desempate (ver o resumo da etapa 0).

Número de "olhadas" informais: pelo menos 15. Os p-valores da etapa 2 não estão
corrigidos para isso.

### Plano de teste

**1. Confirmatório (prospectivo) — o único teste capaz de confirmar H1**

Os concursos a partir do 3092 ainda não foram vistos por nenhuma análise.

- **Dados:**
  - **A** = concursos 1546–3091 (fixo).
  - **B** = concursos 3092 a 3091+M, com M definido pela análise de poder da
    etapa 3 **antes** de qualquer consulta a B. Excluir as edições da Mega da
    Virada de B? **Não**: H1 fala do equipamento ou processo de sorteio, não
    dos apostadores.
- **Estatística primária:** S = Σᵢ (fᵢᴬ − eᴬ)·(fᵢᴮ − eᴮ), onde fᵢ é a frequência
  da dezena i no trecho e e = 0,1·(número de concursos). É a covariância entre os
  desvios de A e de B: cresce quando as dezenas desviam para o mesmo lado nos dois
  trechos, e não precisa de nenhum parâmetro estimado.
- **Distribuição nula:** A fica fixo. B é simulado como M sorteios uniformes,
  com 100.000 réplicas e seed 20261127. p unilateral = P(S_nulo ≥ S_obs), usando
  `megasena.simulation`.
- **Decisão:** rejeitar H0 se p < 0,05. Teste único, sem correção adicional.
- **Hipóteses específicas (secundárias):**
  - **H1a:** a dezena 10 sai em mais de 10% dos concursos de B.
  - **H1b:** a dezena 26 sai em menos de 10% dos concursos de B.
  - Teste binomial unilateral para cada uma, com Bonferroni (α = 0,025 cada).

**2. Análises de sensibilidade nos dados já vistos (etapa 3, não confirmatórias)**

Elas usam as mesmas observações que geraram H1. Mesmo com validação fora da
amostra *dentro* de 1–3091, servem para medir consistência, não para confirmar.

- Ponto de mudança sem escolha manual: CUSUM e Pettitt por dezena, com BH nas 60.
  Em paralelo, um teste multivariado (qui² em janela com permutação, ou
  ruptures). Pergunta: o ponto estimado cai perto de 1546? Relatar o intervalo
  de confiança do ponto, não só a estimativa.
- Walk-forward: estimar p por dezena (beta-binomial com shrinkage) numa janela
  e avaliar no trecho seguinte com Brier e log-loss contra o nulo de 10%.
- Explicações alternativas a investigar antes de qualquer interpretação
  (**a verificar** em fontes oficiais da Caixa): troca de equipamento, de
  conjunto de bolas ou de local de sorteio por volta de 2013, e as mudanças de
  calendário (em 2026 surgem sorteios de domingo).

### Resultado

(preencher depois de rodar o teste confirmatório, sem editar o plano acima)

### Adendo 2026-11-27 (antes de rodar a etapa 3): parâmetros das análises de sensibilidade

Fixados antes de qualquer execução:

- **Por dezena:** p̂, IC de Wilson a 95%, z binomial e p bilateral. Bonferroni
  (α = 0,05/60) e BH (q = 0,05), em três períodos: total, 1–1545 e 1546–3091.
- **Ponto de mudança por dezena:**
  - **Estatística:** K = maxₜ |Aₜ − t·S/n|, onde Aₜ é o número de aparições até
    o concurso t e S o total.
  - **Pettitt:** numa série binária a estatística de Pettitt é n·(Aₜ − t·S/n),
    então ele é idêntico ao CUSUM. O relatório mostra a identidade e roda um só.
  - **p-valor:** por permutação (2.000 permutações, seed 301), com o assintótico
    de Kolmogorov como conferência. BH sobre as 60 dezenas.
- **Ponto de mudança multivariado:**
  - Tₜ = Σᵢ (Aᵢₜ − t·Sᵢ/n)² / Var_hiper(Aᵢₜ | Sᵢ), e a estatística é M = maxₜ Tₜ,
    com t entre 5% e 95% de n.
  - p por permutação da ordem dos concursos (1.000 permutações, seed 302).
  - "Perto de 1546" = t̂ entre 1446 e 1646. Isso é descritivo, sem teste próprio.
- **Walk-forward:**
  - **Modelo:** beta-binomial com média 0,1 e concentração κ estimada por
    momentos na janela de treino. Se a variância entre dezenas não passa da
    binomial, o modelo vira o nulo.
  - **Janelas:** treino móvel de 500 concursos, teste nos 100 seguintes, passo de
    100. Variante com janela expansível.
  - **Métricas:** log-loss e Brier contra p = 0,1. p unilateral (o modelo é
    melhor que o nulo) obtido rodando o mesmo walk-forward em 1.000 históricos
    uniformes simulados (seed 303).
  - **Ilustrações:** curva de calibração e matrizes de confusão com limiares 0,5 e 0,11.
- **Bayes:** τ̂ (desvio-padrão entre as dezenas das probabilidades verdadeiras),
  estimado por momentos, e médias a posteriori por período. Para as dezenas 10 e 26,
  P(p > 0,1 | dados) com o prior estimado no mesmo período. Descritivo.

---

## H2 — coocorrência de pares e trincas

- **Formulada e registrada:** 2026-11-27, antes de qualquer análise de pares.
- H0: cada par aparece com probabilidade C(58,4)/C(60,6) = 1/118 por concurso.
- **Teste:** contagem de cada um dos 1.770 pares, binomial exato bilateral, BH
  (q = 0,05) e Bonferroni. Teste global: qui² das 1.770 contagens contra o nulo
  simulado (1.000 históricos, seed 304).
- **Trincas:** só um teste global (a contagem máxima entre as 34.220 trincas
  contra o máximo simulado, mesmas réplicas), porque o esperado por trinca é 1,8
  e o poder individual é praticamente nulo.
- **Ressalva:** se H1 for verdadeira, os pares herdam o viés das dezenas. Por
  isso também se relata, como exploratório, o esperado condicionado às
  frequências marginais.

## H3 — dependência serial

- **Formulada e registrada:** 2026-11-27. A repetição com o concurso anterior
  (defasagem 1) já foi vista na etapa 2 (p = 0,065). As demais defasagens não.
- H0: concursos independentes.
- **Teste A:** sobreposição média entre os concursos t e t+L, para L = 1..10,
  contra 0,6. A variância é a hipergeométrica (0,494), e as sobreposições
  consecutivas são não correlacionadas sob H0. Bonferroni sobre 10 defasagens.
- **Teste B:** teste de sequências (runs, Wald–Wolfowitz) por dezena, condicional
  ao número de aparições, com BH sobre 60.

## Análise de poder (define o M do teste prospectivo de H1)

- **Uma dezena:** número de concursos para detectar 10% → 12% e 10% → 13% com
  poder de 80%, α bilateral de 0,05 e de 0,05/60. Fórmula normal, conferida por simulação.
- **Teste prospectivo S de H1:**
  - O cenário supõe H1 verdadeira, com probabilidades iguais às médias a
    posteriori beta-binomiais de 1546–3091 (melhor caso realista).
  - Poder estimado para M ∈ {150, 300, 450, 600, 900, 1200, 1500} (2.000 réplicas
    por M, seed 305), sorteando com pesos pelo truque de Gumbel-top-6.
  - M = o menor da grade com poder ≥ 80%. Se nenhum chegar lá, M = 1.500, e o
    poder obtido fica registrado. O valor escolhido entra aqui como adendo.

---

## Adendo 2026-11-27 (depois de rodar a etapa 3)

Números em `reports/etapa3.md` e `reports/etapa3_resultados.json`, gerados por
`make report`.

- **H1, M fixado:** pelo critério da análise de poder, **M = 450**. O teste
  prospectivo S usa os **concursos 3092 a 3541**. Poder estimado de 83,5% no
  cenário em que H1 é verdadeira, com as probabilidades a posteriori de
  1546–3091. Nenhum desses concursos foi visto. A estatística, a seed (20261127)
  e o critério (p < 0,05 unilateral) ficam congelados como estão acima.
- **H1, sensibilidade:** nenhum ponto de mudança significativo por dezena após BH.
  O teste multivariado dá p = 0,047, com t̂ no concurso 1738 (2015), fora da faixa
  1446–1646. No walk-forward expansível, Δlog-loss > 0 com p = 0,006, inteiramente
  devido às dezenas 26 e 10 (decomposição exploratória).
- **H2, resultado:** o teste global pré-registrado (qui² dos pares) rejeita no
  limite (p = 0,047). Nenhum par individual passa por BH ou Bonferroni, e as
  trincas não se destacam (p = 1,0). Exploratório: condicionando às frequências de
  cada dezena (cadeia de trocas), p = 0,63. O excesso é explicado pelas
  marginais, sem indício de associação entre dezenas.
- **H3, resultado:** não rejeitada. Nenhuma defasagem de 1 a 10 se destaca após
  Bonferroni, e nenhuma dezena no teste de sequências após BH.
- **Correção registrada:** na etapa 2, a dezena 10 passava de Bonferroni pelo z
  normal. Com o teste binomial exato, p = 0,0011 > 0,05/60, então ela **não** passa.
  A dezena 26 passa (p ajustado 0,019).

---

## Adendo 2026-11-28 (antes de rodar): probabilidade preditiva bayesiana (M4) e ordem de extração (H5)

### M4: probabilidade de uma combinação levando o histórico em conta

Não é um teste confirmatório. As frequências de 1–3091 já foram vistas na etapa 3,
então isto é a **especificação de um modelo**, fixada antes de calcular, para que o
número final não dependa de escolhas feitas depois de ver o resultado.

- **Dados:** concursos 1–3091 (nada de 3092 em diante).
- **M0 (justo):** cada sorteio é uniforme.
- **M1(τ, A):** os concursos antes de τ são justos. De τ em diante, as dezenas têm
  pesos θ ~ Dirichlet(A/60, …, A/60) e o sorteio é Plackett-Luce com esses pesos.
  - Verossimilhança das frequências: multinomial (M0, θ = 1/60) contra
    Dirichlet-multinomial (M1). As contagens e o total são multiplicados por
    c = `theory.chi2_scale()` ≈ 0,915, para corrigir o fato de as 6 bolas de um
    sorteio serem sem reposição (variância Np(1−p)·60/59 por dezena, e não a da
    multinomial). O mesmo fator vale para M0 e M1.
  - τ: grade {1, 51, 101, …, 3051}, a priori uniforme. τ = 1 é "viés no histórico todo".
  - A: 17 valores log-espaçados de 10³ a 10⁷ (4 por década), a priori uniforme.
    A = 10³ corresponde a um desvio-padrão de ~2,4 pontos percentuais na chance
    de cada dezena; A = 10⁷, a ~0,02 ponto.
- **A priori:** P(M0) = 0,5 no resultado principal. Sensibilidade com
  P(M0) = 0,9 e 0,99, que é a escolha do usuário a registrar.
- **Preditiva para uma aposta:** P(M0 | dados)·P₀ + Σ P(τ, A | dados)·E[P_PL(aposta | θ)].
  A esperança sob M1 é tomada sobre 400 amostras conjuntas (τ, A, θ) da posterior
  de M1, com seed 20261128. Probabilidade Plackett-Luce exata (`weighted`).
- **Validação do método (obrigatória, antes de interpretar):**
  - 200 históricos justos simulados (seed 20261129): relatar a distribuição de
    P(M0 | dados).
  - 50 históricos com o viés do cenário H1 (pesos de `prob.bias_weights` a partir
    de 1546, seed 20261130): relatar a taxa de detecção.
  - Se, nos históricos justos, a mediana de P(M0 | dados) ficar abaixo de 0,5, o
    método está descalibrado. Isso será relatado, e o resultado nos dados reais não
    será interpretado.
- **Candidato externo a ponto de mudança:** segundo a Wikipédia em português (trecho
  sem referência, a confirmar em fonte oficial), até 2009 o sorteio usava dois globos
  de metal, com reposição, e desde o concurso **1140** (31/12/2009) usa um único globo
  de acrílico com bolas de 01 a 60. Isso entra só como relato: P(τ = 1151 | dados) é
  o ponto da grade mais próximo e será mostrado. Não muda a priori principal.

### H5: a ordem de extração depende da dezena?

Os dados de ordem (`dezenasSorteadasOrdemSorteio`, API do portal da Caixa) ainda
**não foram vistos**: o download começou agora. Isto é confirmatório.

- **Dados:** concursos 1–3091. Antes de qualquer teste, `megasena.ordem conferir`
  tem de mostrar que cada ordem é uma permutação das dezenas da planilha. Se não
  for, parar e relatar.
- **Nulo:** num sorteio justo, a ordem das 6 dezenas é uma permutação uniforme,
  independente de quais dezenas são.
- **Teste principal (direcional, Plackett-Luce):** correlação de Spearman entre a
  frequência de cada dezena em 1–3091 e a sua posição média de extração (1 a 6).
  Sob um viés de peso, as dezenas mais frequentes tenderiam a sair mais cedo
  (correlação negativa). p unilateral por permutação: as ordens são embaralhadas
  dentro de cada sorteio, com 10.000 repetições e seed 20261131. Rejeita se p < 0,05.
- **Secundários:**
  1. Teste global: Σ_b n_b·(posição média_b − 3,5)² / (35/12), com p por permutação
     (mesmas repetições).
  2. Por dezena: posição média com p por permutação e correção BH.
  3. Tabela dezena × posição (60×6): qui² com p por permutação.
- **Exploratório (declarado já):** os mesmos testes separados em antes e depois do
  concurso 1140.

### Adendo 2026-11-28 (antes de ver os dados de ordem): poder de H5 e calibração de M4

- **Poder de H5:** 40 históricos de 3.091 sorteios Plackett-Luce, com os pesos do
  cenário H1 (`prob.bias_weights`) em todo o período, 200 permutações cada, seed
  20261132. O teste principal rejeita em **2,5%** dos casos (mediana de p = 0,46).
  Isso é o nível do teste: **H5 não tem poder** contra um viés do tamanho do de
  H1. Um resultado negativo não diz nada sobre H1. Um positivo indicaria outra
  coisa (efeito de ordem grande, ou problema na gravação da ordem), a investigar.
  O teste continua como registrado, porque é barato e confere os dados.
- **Calibração de M4** (`python -m megasena.preditiva --validar`):
  - Em 200 históricos justos, a mediana de P(M0 | dados) foi 0,646, e nenhum ficou
    abaixo de 0,5. Pelo critério registrado, o método está **calibrado**.
  - Nos 50 históricos com o viés de H1, a mediana foi 0,567, com detecção (P < 0,5)
    em 20%. O método é conservador: favorece "justo" quando o viés é pequeno.
- **M4 nos dados reais (1–3091):** com P(M0) = 0,5, 0,9 e 0,99 a priori, a
  posterior fica em 0,347, 0,827 e 0,981. O valor 0,347 está abaixo de todos os
  200 históricos justos simulados, o que é coerente com o qui² da etapa 3
  (p ≈ 0,004). Os τ mais prováveis são 1851, 1451 e 1651, cada um com cerca de 6%,
  sem concentração. O τ = 1151, perto da troca de globo, ficou com 1,9%, contra
  1,6% a priori. Para a aposta 03 14 15 32 47 59, o fator preditivo da sena é
  0,961, e de 0,940 condicional a haver viés (90% entre 0,74 e 1,06).

### Resultado de H5 (2026-11-28, `python -m megasena.ordem analisar`)

- **Dados:** 3.091 concursos baixados da API. Todas as ordens são permutações das
  dezenas da planilha.
- **Teste principal: não rejeita.** O Spearman entre a frequência e a posição média
  foi −0,104 (ao acaso, 95% entre −0,25 e 0,26), com p unilateral de 0,217.
- **Secundários:**
  - Global: p = 0,55.
  - Tabela dezena × posição: p = 0,90.
  - Nenhuma dezena passa por BH. A mais extrema é a 23 (p = 0,025, q = 0,83).
  - As dezenas 10 e 26 têm posição média de 3,50 e 3,53, ou seja, nada.
- **Lembrete:** o poder contra um viés do tamanho do de H1 é de cerca de 2,5%, então
  este resultado não informa sobre H1.
- **Exploratório (antes e depois do concurso 1140):**
  - Nos dois trechos, o teste principal não rejeita.
  - Achado não previsto: em **1–1139**, as posições são **uniformes demais**. A
    estatística global foi 34,5, quando o esperado ao acaso é cerca de 60. Na cauda
    inferior, o p é 0,004 tanto na global quanto na tabela (2.000 permutações, seed 7).
  - Em 1140–3091, a global é normal (p inferior 0,70), e a tabela também tende a
    uniforme (p inferior 0,018).
  - Um processo aleatório não costuma produzir posições tão equilibradas. Hipóteses a
    investigar, nenhuma testada:
    1. Para os concursos antigos, a "ordem de sorteio" da API pode não ser a ordem
       real, por exemplo se foi reconstruída ou digitada depois.
    2. Pode ser acaso, já que este teste de cauda inferior não estava registrado e
       foi feito depois de ver os dados.
  - Não usar a ordem de 1–1139 como dado de extração até esclarecer isso com a Caixa.

## Adendo 2026-11-30: modo --tudo e comando do teste de H1

- O plano de H1 não muda: A = 1546–3091, B = 3092–3541, S, 100.000 réplicas, seed
  20261127, p < 0,05 unilateral; H1a e H1b com α = 0,025. Ele agora roda em
  `python -m megasena.h1` (`make h1`), que mostra o resultado só com B completo
  (450 concursos). `--parcial` mostra o parcial, marcado como exploratório.
- A pedido de quem conduz o projeto, as análises ganharam o modo `--tudo` (até o último
  concurso). Usá-lo para olhar a frequência das dezenas em B antes do fim do teste
  compromete H1; a saída avisa. O padrão continua 1–3091.
- Registro honesto do que já foi visto de B até esta data: o concurso 3092 entrou nos
  dados com `make atualizar`; o parcial de H1 com esse único concurso foi rodado uma
  vez ao conferir o comando (S = −21,6, p = 0,71: sem informação com 1 de 450), e o
  `geral --tudo` foi rodado uma vez para a aposta 03 14 15 32 47 59, ao conferir o modo.
