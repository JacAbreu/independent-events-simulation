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

- Validação só temporal (walk-forward), hiperparâmetros ajustados dentro da janela de
  treino. Nunca k-fold aleatório.
- Métricas: log-loss e Brier contra o nulo, calibração. Sem peso de classe (estraga a
  calibração). Acurácia só como ilustração da taxa base.
- Todo modelo novo roda em R, S0 e S1 com o mesmo código. Os históricos sintéticos usam
  as mesmas seeds registradas no script.
- Não tocar nos concursos 3092+ fora do teste confirmatório registrado em `reports/hipoteses.md`.

## Palpites prospectivos

`make palpite` (ou `python -m megalearn.palpite`) pede ao modelo as dezenas de maior
probabilidade para o próximo concurso e grava em `registro/palpites.jsonl`, junto com
uma aposta aleatória de controle e as 60 probabilidades. O modelo fica treinado só em
1–3091 (`TRAIN_LAST`) enquanto H1 estiver aberta. `make conferir` pontua os palpites
já sorteados (acertos, posição média das sorteadas no ranking, ΔLL) e o acumulado.
O registro só cresce, nunca é editado; palpite gravado depois das 11h do dia do sorteio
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
- [ ] **Rodar o `make treinar` de novo** com padrões menores para esta máquina (logística 100 históricos, boosting 10, `workers` 4), medindo a RAM antes com uma rodada pequena.
- [ ] **Palpite com várias apostas (opcional):** `make palpite APOSTAS=20 DEZENAS=6` ou `APOSTAS=2 DEZENAS=9`.
  - Apostas montadas pelas probabilidades do modelo, com a menor sobreposição possível (reaproveitar `megasena.apostas`).
  - Grupo de controle aleatório do mesmo tamanho.
  - Custo virtual pela tabela da Caixa.
  - No `conferir`: acertos por aposta, a melhor aposta, se algum prêmio saiu, e a comparação entre o modelo e o controle.
