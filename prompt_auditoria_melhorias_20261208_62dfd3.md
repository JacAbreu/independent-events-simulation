# PROMPT: Auditoria de bugs e plano de melhorias (estado atual do megalearn)

Leia o CLAUDE.md inteiro, depois inspecione o repositório como ele está hoje:
`go/cmd/megalearn/`, `python/src/megalearn/` (módulos `palpite`, `conferir`,
`theory`), `Makefile`, e os dados de treino (1–3091). NÃO assuma que o
PROMPT_INICIAL.md original descreve o estado real — ele está desatualizado.
O estado real é: motor Go `megalearn` + pacote Python com backtesting
walk-forward, modelos `bayes_ponto` e `bayes_expansivel`, controles aleatórios
e estratégias de comparação (quentes, atrasadas, quadras, repete_ultimo,
quentes_100, aleatoria_2).

Regras:
- NÃO altere lógica de modelo nem `theory.py` sem antes me mostrar a divergência.
- NÃO "conserte" teste para fazer passar. Se um número não bater, PARE e reporte:
  valor esperado, valor obtido, cálculo intermediário, hipótese de causa.
- Para cada item abaixo, produza: (a) diagnóstico com evidência (arquivo:linha),
  (b) patch proposto, (c) teste que prova que o bug existia e que foi corrigido.
- Ordem de execução: FASE 1 (bugs) antes de FASE 2 (melhorias). Pare ao fim de
  cada fase e me mostre o resumo antes de seguir.

## FASE 1 — BUGS A INVESTIGAR (bloqueantes)

### B1. Parsing de APOSTAS no Makefile (prioridade máxima)
Evidência no output:
  `make apostas  APOSTAS="07 11 16 25 30 49/05 10 17 27 37 53/..."`
o eco mostra `APOSTAS=07 11 16 25 30 49` SEM aspas, e o segundo comando
(`python -m megalearn.palpite --minhas "..."`) tem aspas. Suspeita: a regra do
Makefile usa `$(APOSTAS)` sem aspas, quebrando em espaços; ou usa `$@`/`$*`
indevidamente; ou há dupla expansão.
Investigar:
- Mostre a regra `apostas` do Makefile.
- Confirme se a string chega intacta ao Python (adicione `print(sys.argv)` temporário
  ou use `--minhas "$(APOSTAS)"`).
- Verifique se `/` no início de um bloco (`/ 02 10 13...`) é tratado como separador
  ou como parte do token; o espaço após `/` pode gerar bloco vazio.
Entregar: teste que roda `make apostas APOSTAS="A/B/C/D"` e verifica que 4 blocos
de 6 dezenas chegam ao Python, incluindo o caso com espaço após `/`.

### B2. Registro de apostas: "apostadas" vs. "palpites"
Evidência: no `conferir` do 3093, seção 3 lista 8 números, mas só 4 foram feitos
via `make apostas` neste dia; os outros 4 são de 30/11. O rótulo diz
"(escolhidos por você, apostados ou não)" e o acumulado soma "8 apostas, 4 acertos,
esperado 4.8" misturando custos diferentes.
Investigar:
- Onde o registro persiste (arquivo? sqlite? JSON?) e qual campo distingue
  aposta paga de palpite.
- Se não há distinção, o acumulado de custo/retorno está errado por construção.
Entregar: separar em duas seções no `conferir` (APOSTAS PAGAS vs. PALPITES
REGISTRADOS), com acumulados independentes; teste que registra 2 pagas + 2
palpites e verifica que os acumulados não se misturam.

### B3. Consistência do dataset de treino (1–3091)
Investigar antes de qualquer conclusão estatística:
- Total de concursos = 3091? Há concursos faltando ou duplicados?
- Todas as dezenas em [1,60]? Nenhum sorteio com dezena repetida?
- Soma das frequências = 6 * n_concursos?
- O dataset usado pelo Go é o mesmo usado pelo Python? (hash dos arquivos)
Entregar: script `python/src/megalearn/validate_dataset.py` + teste pytest que
falha com mensagem clara se qualquer invariante quebrar. Reportar contagens
exatas (n, min, max, duplicatas, fora de faixa).

### B4. Determinismo e reprodutibilidade dos modelos
Evidência: `bayes_ponto congelado (treino 1–3091)` e `atualizado (treino 1–3093)`
produzem o MESMO palpite `10 11 27 35 38 53` no 3096, mas ΔLL diferentes
(-4.94e-05 vs +2.57e-04 no 3093). Investigar:
- As sementes de RNG (Python e Go) estão fixas e logadas?
- O "congelado" realmente usa só 1–3091? O "atualizado" usa 1–3093?
- Por que o palpite do 3096 é idêntico se os treinos diferem? (esperado: pode
  coincidir, mas confirmar que não é bug de cache/serialização)
Entregar: log de seed + hash do estado do modelo em cada execução; teste que
roda duas vezes e compara saída byte-a-byte; teste que confirma que congelado
e atualizado divergem em pelo menos um concurso do backtest (ou justifica se não).

### B5. ΔLL e z: definição e sinal
Evidência: `ΔLL -4.94e-05 (positivo = melhor que o nulo)` mas o valor é negativo
e o texto diz "positivo = melhor". No 3094, `ΔLL +2.57e-04` com `z = +0.57`.
Investigar:
- A definição de ΔLL está documentada? (LL_modelo − LL_nulo? por dezena? por
  concurso? normalizado por n?)
- O sinal está coerente com a definição? O `z` é de quê exatamente (acertos vs.
  esperado? posição média? ΔLL bootstrap?)
- `z = +0.57` para 1 acerto vs. 0.6 esperado: qual a variância usada?
Entregar: docstring/markdown com a fórmula exata de ΔLL e z; teste unitário com
caso sintético (modelo = nulo → ΔLL = 0, z = 0; modelo = oráculo → ΔLL > 0, z > 0).

## FASE 2 — MELHORIAS (após FASE 1 fechada)

### M1. Acumulação com poder estatístico
- Acumular ΔLL e z ao longo de N concursos com IC bootstrap (não só ponto).
- Definir N mínimo para detectar ΔLL = 1e-3 com poder 0.8; reportar poder atual
  com N=1, 10, 100.
- Relatório `reports/backtest_acumulado.md` com tabela por concurso e curva
  acumulada.

### M2. Critério de sucesso reformulado
Substituir "acertar" por:
- Calibração: Brier score e log-loss vs. baseline uniforme, com IC.
- Ordenação: AUC "dezena sorteada vs. não sorteada"; posição média com teste t
  ou bootstrap vs. 30,5.
- ΔLL acumulado com IC.
Documentar em `reports/hipoteses.md` (H1: modelo ordena melhor que o acaso;
H0: não ordena).

### M3. Separação aposta paga vs. palpite + relatório de custo
- Schema de registro com campo `tipo: paga|palpite` e `valor`.
- `make conferir` reporta ROI separado; nunca somar os dois.
- Teste que impede mistura no acumulado.

### M4. Alinhar CLAUDE.md ao estado real
Reescrever CLAUDE.md para descrever: motor Go `megalearn`, módulos Python
(`palpite`, `conferir`, `theory`), modelos (`bayes_ponto`, `bayes_expansivel`),
dataset 1–3091, métricas (ΔLL, z, posição média), e o fato de que o resultado
atual é indistinguível do acaso. Remover referências a `analises_iniciais/` se
não existirem mais.

### M5. Estratégias de comparação: padronizar e documentar
`quentes`, `atrasadas`, `quadras`, `repete_ultimo`, `quentes_100`, `aleatoria_2`
têm definições explícitas? Documentar cada uma (janela, critério, tie-break) em
`docs/estrategias.md` e testar com dataset sintético.

## Formato do relatório final (pare aqui e me mostre)

1. Tabela: bug → evidência (arquivo:linha) → causa raiz → patch → teste.
2. Para B1: antes/depois do parsing com 4 blocos e com espaço após `/`.
3. Para B3: contagens exatas do dataset.
4. Para B5: fórmulas de ΔLL e z, com caso sintético.
5. Decisões tomadas onde o CLAUDE.md era ambíguo.
6. O que NÃO foi feito e por quê.
7. `make test` verde em clone limpo.

NÃO avance para M1–M5 sem meu OK após a FASE 1.