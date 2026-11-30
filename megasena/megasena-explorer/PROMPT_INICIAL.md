Leia o CLAUDE.md inteiro antes de qualquer coisa. Ele tem o contexto do projeto, os dados, a referência teórica, os resultados que já temos e o roteiro.

Vamos continuar o projeto Mega-Sena Explorer com a arquitetura híbrida: Python para análise e Go para o motor de simulação.

Comece pela **Etapa 0**:
1. Estruture o repositório como descrito (uv + pyproject em `python/`, `go mod` em `go/`, Makefile ou justfile).
2. Migre a lógica de `analises_iniciais/` para o pacote `python/src/megasena/`, com `theory.py` contendo as probabilidades exatas.
3. Escreva testes pytest que reproduzam os números das etapas 1–2 do CLAUDE.md (validação do dataset, frequências, qui-quadrado, distribuições observadas × teóricas). Se algum número não bater, me avise antes de "corrigir" o teste.
4. Crie `reports/hipoteses.md` e registre a hipótese H1 com o plano de teste da etapa 3, antes de rodar qualquer teste confirmatório.
5. Faça o commit inicial no git.

Ao terminar a Etapa 0, pare e me mostre um resumo: a estrutura criada, os testes passando e qualquer divergência encontrada. Depois seguimos para a Etapa 3.
