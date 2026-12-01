# Vazamento de memória do `np.unique` (NumPy 2.4.1)

Investigação feita em 01/12/2026, a partir do consumo de RAM do `make treinar`
(boosting, `python/src/megalearn/hgb.py`).

## Resumo

- **Sintoma:** o boosting retinha cerca de 36 MB por histórico avaliado. Com 41 históricos,
  o processo chegou a 1,9 GB.
- **Causa:** um bug do **NumPy 2.4.1**. O `np.unique` passou a usar uma tabela hash
  (`_unique_hash`, em `numpy/lib/_arraysetops_impl.py`), e nessa versão ela guarda uma
  cópia inteira da entrada, a cada chamada com array float, e nunca a libera.
- **Por que atinge o projeto:** o scikit-learn chama `np.unique` em float a cada ajuste do
  `HistGradientBoostingClassifier`: no binning (`binning.py:58`, uma vez por atributo) e no
  `cached_unique(y)`.
- **Situação no NumPy:** **o bug já foi corrigido a partir da 2.4.2.** As notas dessa versão
  trazem o destaque "Fixes memory leaks", provavelmente o PR #30709, "BUG: Fix some bugs found
  via valgrind". Isso não foi confirmado no diff. **Não é preciso reportar.**
- **Solução recomendada:** atualizar o NumPy de 2.4.1 para 2.4.6, a última correção da mesma
  série 2.4. Veja a seção "Impacto de trocar a versão".

## Reprodução mínima

O arquivo `docs/numpy_unique_leak_repro.py` só depende do NumPy:

```python
import gc
import numpy as np

def rss_mb():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS"):
                return int(line.split()[1]) // 1024

x = np.random.default_rng(0).random(1_000_000)  # float64, 7.6 MiB
start = rss_mb()
for _ in range(50):
    np.unique(x)
    gc.collect()
print(f"numpy {np.__version__}: RSS grew {rss_mb() - start} MiB after 50 calls")
```

Resultado de cada versão, cada uma num venv isolado (Linux x86_64, Python 3.12.3):

| NumPy | Memória que sobra após 50 chamadas |
|---|---|
| 2.2.6 | 0 MiB |
| 2.3.5 | 3 MiB |
| **2.4.1** (a instalada) | **391 MiB**, uma cópia de 7,6 MiB por chamada |
| 2.4.2 | 2 MiB |
| 2.4.3 | 2 MiB |
| 2.4.6 | 2 MiB |
| 2.5.5 | 1 MiB |

Isolando o problema na 2.4.1:

| Chamada | Memória que sobra |
|---|---|
| `np.unique(float64)` | +381 a 392 MB |
| `np.unique(float64, return_counts=True)`, pelo caminho de ordenação | +1 MB |
| `_unique_hash(float64)` chamada diretamente | +381 MB |
| `_unique_hash(float32)` chamada diretamente | +191 MB |
| `_unique_hash(int64)` chamada diretamente | +37 MB |

No próprio boosting, com 4 históricos e uma thread:

| | Memória do processo | Resultado (ΔLL) | CPU |
|---|---|---|---|
| NumPy 2.4.1 | 208 → 344 MB, crescendo | igual | 6,9 s |
| 2.4.1 forçando o caminho por ordenação | 165 → 180 MB, estável | igual | 6,7 s |

## Impacto de trocar a versão

| Opção | O que muda | Risco |
|---|---|---|
| **Atualizar para 2.4.6 (recomendada)** | Uma linha do `megasena-explorer/python/requirements.lock` (`numpy==2.4.1` → `2.4.6`) | Baixo. É versão de correção da mesma série: corrige bugs sem mudar a API. O `pyproject` do explorer pede `numpy>=2.4`, o scipy 1.17 aceita `<2.7` e o pandas 3.0 e o scikit-learn 1.8 aceitam. |
| Atualizar para 2.5.5 | Muda a série (2.4 → 2.5) | Médio. Pode trazer mudanças de comportamento e avisos de depreciação. Não há motivo para ela agora. |
| Voltar para 2.3.5 | Exige mudar o `pyproject` do explorer (`numpy>=2.4`) e o lock | Médio. É voltar no tempo para fugir de um bug que já foi corrigido para a frente, e pode perder outras correções da série 2.4. |
| Manter 2.4.1 com contorno no código | Wrapper que força o caminho por ordenação para float | Baixo, mas é um remendo em função interna do NumPy (`_unique_hash`), que pode mudar de nome. |

**Reprodutibilidade:** os números do projeto vêm de geradores com seed fixa
(`np.random.default_rng`, PCG64). A sequência desses geradores é estável entre versões de
correção. Mesmo assim, depois de trocar a versão, rodar `make test` nos dois diretórios, que
conferem os números das etapas 2 a 4 e o Go contra o Python, antes de confiar nos relatórios.

**Como atualizar**, depois de aprovado. O venv é compartilhado pelo explorer e pelo learning:

```bash
source ~/python-environment/venv/bin/activate
pip install "numpy==2.4.6"
sed -i 's/^numpy==2.4.1$/numpy==2.4.6/' ~/studies/independent-events-simulation/megasena/megasena-explorer/python/requirements.lock
make -C ~/studies/independent-events-simulation/megasena/megasena-explorer test
make -C ~/studies/independent-events-simulation/megasena/megasena-learning test
python docs/numpy_unique_leak_repro.py    # deve mostrar ~0–3 MiB
```

## Como reportar um bug ao NumPy (para a próxima vez)

Não foi necessário reportar este, porque já estava corrigido. O roteiro vale para o NumPy e
para quase todo projeto científico em Python (SciPy, pandas, scikit-learn):

1. **Confirmar na versão mais recente.** Instale a última versão num venv separado e rode a
   reprodução, como foi feito acima. Se o bug sumiu, ele já foi corrigido, e basta atualizar.
   Este foi o passo que encerrou o caso.
2. **Procurar se já foi reportado.** Em https://github.com/numpy/numpy/issues, pesquise
   palavras-chave (`unique memory leak`, `unique_hash`), incluindo as issues fechadas
   (remova `is:open` do filtro).
3. **Reduzir a uma reprodução mínima**: poucas linhas, só com NumPy, sem dados próprios.
   Os mantenedores precisam conseguir colar e rodar.
4. **Coletar as versões:**
   ```bash
   python -c "import numpy, sys; print(numpy.__version__, sys.version); numpy.show_runtime()"
   ```
5. **Abrir a issue:** é preciso ter conta no GitHub. Em https://github.com/numpy/numpy/issues/new/choose
   escolha **"Bug report"** e preencha o modelo:
   - **Describe the issue:** o que acontece e o que se esperava. Exemplo: "np.unique leaks a
     copy of its float input on every call (RSS grows ~7.6 MiB per call on a 7.6 MiB array)".
   - **Reproduce the code example:** o código mínimo.
   - **Error message:** a saída, mesmo que não haja erro (aqui, o crescimento da RSS).
   - **Python and NumPy Versions / Runtime Environment:** a saída do passo 4.
   - **Context:** como você chegou nele (aqui: scikit-learn HistGradientBoosting num loop).
6. **Escrever em inglês, objetivo e cordial.** Os mantenedores são, em grande parte,
   voluntários. Acompanhe as respostas, porque eles podem pedir um teste extra.
7. **Contornar enquanto não há correção:** fixar outra versão, ou aplicar o remendo no código
   com um comentário apontando para a issue.

Fontes: [notas do NumPy 2.4.2](https://numpy.org/doc/stable/release/2.4.2-notes.html),
[PR #26018 (unique com tabela hash)](https://github.com/numpy/numpy/pull/26018),
[notas do NumPy 2.4.0](https://numpy.org/devdocs/release/2.4.0-notes.html).

## Resolução (01/12/2026)

NumPy atualizado de 2.4.1 para **2.4.6** no venv compartilhado, e `requirements.lock` do explorer
ajustado. `pip check` sem conflitos; a reprodução mínima agora mostra 2 MiB (antes 391 MiB).
Testes depois da troca: explorer 135 testes Python + Go, learning 13 testes Python + Go, todos
passando — os números das etapas 2–4 conferidos pelos testes não mudaram.
