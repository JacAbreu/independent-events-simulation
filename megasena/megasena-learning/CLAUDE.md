# Mega-Sena Learning — aprendizado de máquina contra o nulo

Projeto irmão do `../megasena-explorer` (exploração e testes). Aqui se treinam e
refinam modelos que tentam prever a presença de cada dezena no próximo concurso.
**Valem todos os princípios do CLAUDE.md do explorer**: nada de "previsão de
números" como estratégia, todo modelo é comparado ao nulo de 10%, correção para
testes múltiplos, pré-registro, seeds fixas e números só vindos de scripts versionados.

## Hipótese de trabalho

A expectativa é que nenhum modelo supere o nulo nos dados reais. Um "não superou"
só tem valor se o mesmo pipeline **mostrar que acharia** um viés quando ele existe.
Por isso há dois aprendizados distintos, sempre rodados juntos:

| Trilha | Dados | Papel |
|---|---|---|
| **R** (real) | concursos 1–3091 (exploratório); 3092–3541 só no teste confirmatório pré-registrado | a pergunta de fato |
| **S** (sintético) | S0: históricos justos; S1: viés plantado conhecido (dezena, tamanho, ponto de mudança) | S0 dá a distribuição nula de cada métrica e detecta vazamento; S1 mede o poder |

Leitura do resultado: modelo bate o nulo em R só vale se também não bate em S0;
modelo não bate em R só é informativo na medida do poder em S1.

### Dois aprendizados e três recortes (desde 01/12/2026)

O treino (`make treinar`) não privilegia o corte de 2013. Os cenários sintéticos formam
duas famílias, cada uma com o seu modelo vencedor (e o `palpite` registra os dois):

- **Aprendizado do todo:** viés ao longo de toda a história (constante, vários fracos, crescente).
- **Aprendizado de um ponto em diante:** viés que começa num ponto: sorteado ao acaso em cada histórico,
  em 2013 (um caso entre outros) ou recente.

Nos concursos reais, os modelos aprendem sempre com todo o passado e são pontuados em três
recortes, cada um com o seu p contra S0: **total** (501–3091), **desde 2013** (1546–3091) e
**Mega da Virada** (18 concursos; pouco poder, ver `reports/treino.md`).

## Divisão Go first

- **Go** (`go/`, módulo `megasena/learning`, workspace `go.work` com o explorer para
  reusar `megasena/internal/draw`): tudo que é contagem, simulação e repetição em
  muitos históricos: geração de S0/S1, modelos de contagem e o walk-forward com
  log-loss e Brier, e no futuro permutações/bootstrap e engenharia de atributos em lote.
  Binário `go/bin/megalearn`; contrato em `go/SCHEMA.md`.
- **Python** (`python/src/megalearn/`, depende do pacote `megasena` do explorer):
  calibração de viés, orquestração, modelos com ferramental maduro (scikit-learn;
  depois boosting e redes pequenas, se o poder justificar), relatórios e gráficos.
- Recurso: a prioridade é pouca RAM e pouca CPU total, não tempo de relógio.
  Históricos em disco (`.u64`, memmap), processados um por vez por worker. Medir com
  `/usr/bin/time -f "%M KB %U+%S s"`.

## Regras específicas

- Terminologia: "modelo" é um estimador clássico (regra que dá a probabilidade de cada dezena no
  próximo concurso). Acrescentar um não é "estratégia nova": dizer **variante de estimação**
  (ver README, "Terminologia: modelo quer dizer estimador clássico").

- Validação só temporal (walk-forward), hiperparâmetros ajustados dentro da janela de
  treino. Nunca k-fold aleatório.
- Métricas: log-loss e Brier contra o nulo, calibração. Sem peso de classe (estraga a
  calibração). Acurácia só como ilustração da taxa base.
- Toda variante de estimação acrescentada roda em R, S0 e S1 com o mesmo código. Os históricos sintéticos usam
  as mesmas seeds registradas no script.
- Não tocar nos concursos 3092+ fora do teste confirmatório registrado em `reports/hipoteses.md`.

## Palpites prospectivos

`make palpite` (ou `python -m megalearn.palpite`) pede ao modelo as dezenas de maior
probabilidade para o próximo concurso e grava em `registro/palpites.jsonl`, junto com
uma aposta aleatória de controle e as 60 probabilidades. Desde 02/12/2026 cada modelo
registra duas versões (campo `versao_treino`): **congelado**, treinado só em 1–3091
(`TRAIN_LAST`), que é o teste fora da amostra limpo de H1/HL1; e **atualizado**, treinado
com todos os concursos já sorteados. A versão atualizada lê 3092+ só como dados de treino:
o modelo e os hiperparâmetros continuam os escolhidos em 1–3091, nunca escolhidos olhando
3092+. Desde 02/12/2026 o `palpite` também registra **estratégias de comparação**
(`megalearn.estrategias`, `tipo: "estrategia"`): quadras mais repetidas, quentes (todo o
histórico e últimos 100), atrasadas, repetir o último concurso e uma segunda aleatória.
São regras fixas, não modelos; servem de placar no `conferir`.
Números do usuário: `make apostas APOSTAS="../.."` (próximo concurso) e `make virada APOSTAS="../.."`
(Mega da Virada; registro com `virada: ANO` e `concurso: null`, resolvido pela data 31/12 ou 01/01
quando sorteada, porque o número do concurso não é conhecido de antemão). `make conferir-virada [ANO=]`
mostra só a Virada. Campo `paga` (desde 08/12/2026): `PAGA=1` quando o usuário apostou na Caixa;
sem ele, é palpite dele, não apostado (`--comprado` implica paga; registro antigo sem o campo só é pago
se tiver comprovante). O `conferir` mostra apostas pagas e palpites em seções e acumulados separados,
nunca somados. Correção de registro antigo é uma linha nova `tipo: "correcao"` (`alvo_criado_em`,
`campo: "paga"`, `valor`), aplicada por `registro.effective`; a última vale. Aposta do usuário registrada depois do sorteio só conta com `comprado_em` (horário do
comprovante da Caixa) antes do horário do sorteio. `make conferir` pontua os palpites
já sorteados (acertos, posição média das sorteadas no ranking, ΔLL) e o acumulado.
`make aprendizado` (desde 08/12/2026) retreina o modelo escolhido com 1..c para cada concurso c de 3091
até o último e mostra o estado aprendido (P(viés), ponto de mudança, dezena 10, top-6, maiores mudanças) em
`reports/aprendizado.md`; usa 3092+ só como treino, sem acertos, ΔLL nem p (isso é do `conferir` e do HL1).
Um `treinar` com todos os dados não foi feito de propósito: a escolha do modelo não usa dados reais, então
daria o mesmo modelo, e os p em 3092+ antecipariam o teste confirmatório.
`make tudo` (desde 09/12/2026) é a rotina depois de cada sorteio: `make -C ../megasena-explorer atualizar` →
conferir → aprendizado → palpite; o commit fica com o usuário.
`make bolao N=2 DEZENAS=9 [SAIDA=arq]` (desde 08/12/2026, `megalearn.bolao`): probabilidades do modelo escolhido
treinado com todos os concursos → pesos de Plackett-Luce (`power.calibrate_weights`, seed 20261208) →
`megasena.apostas.choose` (sobreposição ≤ 2, ≤ k // 3 dezenas até 31, sem 3 consecutivas, gulosa pela sena do
modelo). Não grava no registro. Mesma sena de qualquer aposta no sorteio justo. O registro só cresce, nunca é editado; palpite gravado depois das 11h do dia do sorteio
não conta. Commit antes do sorteio serve de prova de data.

## Roteiro

1. **Base Go (feito):** `gen`, `eval` com modelos de contagem, controles R × S0 × S1
   (`make controles`). Go × Python conferidos no walk-forward real.
2. Curva de poder em S1 por tamanho de viés e ponto de mudança; pré-registro do protocolo.
3. Atributos em Go (atrasos, contagens em várias janelas, repetição) → regressão logística
   e boosting em Python, nas três trilhas.
4. Modelo de sequência pequeno, só se a etapa 3 mostrar poder suficiente em S1.
5. Teste confirmatório em 3092–3541, junto com H1 do explorer, com correção conjunta.

Convenções: identificadores em inglês; comentários, docs e relatórios em português.
O usuário faz os próprios commits.

## A fazer

- [x] **Vazamento de RAM no boosting:** bug do NumPy 2.4.1, resolvido atualizando para 2.4.6 em 01/12/2026 (ver `docs/numpy-vazamento-unique.md`). Testes: explorer 135 + Go, learning 13 + Go, todos passando.
- [x] **`make treinar` com banco de cenários** (01/12/2026): 4 cenários S1, modelos de contagem com janelas 1000/1500 e `bayes_auto`; boosting opcional (`--boosting N`); Go com 4 workers. Pico 180 MB, 225 s de CPU. Resultado em `reports/treino.md`.
- [x] **Dois aprendizados (todo × de um ponto em diante) e recortes total / desde 2013 / Virada** (01/12/2026). 431 s de CPU, pico 182 MB.
- [x] **Curva de poder** (`make poder`, `reports/poder.md`, 01/12/2026): 80% de poder só com viés ≥ 14% desde o início; com ponto de mudança desconhecido, nem 15% chega a 80%. O achado real (~11,8%) teria cerca de 30% de poder.
- [x] **Holm sobre os p-valores reais** (`make avaliar`, `reports/avaliacao.md`, 01/12/2026): 6 de 15 resistem (total e desde 2013; expansivel, 1000, 1500); top-6 sem ganho (z −0,4 a +1,7).
- [x] **Reaproveitamento e registro** (01/12/2026): históricos com configuração em `data/synth/<nome>.json` (reaproveita ou complementa com `first`), pontuações em `data/cache/scores/`, uma linha por execução em `reports/treinos.jsonl` e seção "Evolução" no `treino.md`.
- [x] **Reality check de White (2000)** (item 13, 01/12/2026): passo a passo de Romano e Wolf (2005), t padronizado por S0 (Hansen, 2005); `data/cache/nulo_s0.json` gravado pelo treino. p = 0,002 (piso), 6 de 15 resistem, os mesmos do Holm.
- [ ] **Pacote dos históricos para repassar** (`make pacote`): `.u64.zst` + manifesto com seeds, configuração, commit e SHA-256; destino (Zenodo, release do GitHub ou só manifesto) a decidir pelo usuário.
- [x] **Variante de estimação com ponto de mudança** (item 14, 01/12/2026): `bayes_ponto` (`go/internal/wf/changepoint.go`), média bayesiana sobre pontos a cada 50 concursos + hipótese sem viés, prior esparso por dezena (π = 0,9, κ = 200). Poder 66% (todo) e 34% (ponto), escolhido nos dois. Localiza mal o ponto (média dos sintéticos erra centenas de concursos). Curva de poder (`make poder`, com cache): ganha com viés ≥ 13%, empata ou perde com 11–12% (o tamanho do achado real); considerar no pré-registro do HL1.
- [x] **IC do ΔLL por bootstrap sobre concursos** (`make avaliar`, 08/12/2026): Go devolve o ΔLL de cada concurso (`per_draw`); B = 2000, seed 20261208. Os 12 IC (total e desde 2013) contêm o zero, mesmo onde o p contra S0 está no piso: S0 testa "sorteio justo?" (rejeitado), o IC testa "as previsões batem o 10% com folga?" (não). Posição média e AUC são a mesma informação: AUC = (345 − 6 m)/324.
- [x] **Cache conferido por amostra** (01/12/2026): mudança no Go não invalida o cache; reavalia 3 históricos por entrada e mantém se idênticos.
- [ ] **Variante de estimação com esquecimento exponencial** (lacuna, item 15, *concept drift*): contagem com pesos que decaem com a idade, em Go.
- [x] **Custo do treino:** logística agora opcional (`--logistica N`), como o boosting.
- [ ] **Pré-registrar HL1** em `reports/hipoteses.md` antes de usar 3092–3541: modelos, métrica, correção conjunta com H1.
- [ ] **Palpite com várias apostas (opcional):** `make palpite APOSTAS=20 DEZENAS=6` ou `APOSTAS=2 DEZENAS=9`.
  - Apostas montadas pelas probabilidades do modelo, com a menor sobreposição possível (reaproveitar `megasena.apostas`).
  - Grupo de controle aleatório do mesmo tamanho.
  - Custo virtual pela tabela da Caixa.
  - No `conferir`: acertos por aposta, a melhor aposta, se algum prêmio saiu, e a comparação entre o modelo e o controle.
