"""Probabilidades de acerto para uma aposta de 6 a 20 dezenas.

Uso:
    python -m megasena.prob 3 15 14 32 27 58
    python -m megasena.prob 3 15 14 32 27 58 7 --sims 2000000 --seed 1 --vies
    python -m megasena.prob 3 14 15 32 47 59 --historico

Primeiro, os sorteios já realizados que tiveram 4, 5 ou 6 dezenas em comum com a
aposta (com as dezenas em comum); com --historico, só isso. Depois, para 4, 5 e 6 acertos:
  1. a probabilidade exata num sorteio uniforme (combinatória);
  2. a simulação de Monte Carlo do sorteio uniforme (confere a conta exata);
  3. se o número de acertos no histórico (concursos 1–3091) é normal para o acaso;
  4. com --vies: simulação HIPOTÉTICA supondo que o viés estimado em 1546–3091
     (etapa 3, H1 ainda não confirmada) fosse real.

Atenção: é a probabilidade de o sorteio acertar exatamente j das suas dezenas.
Quantos prêmios uma aposta de mais de 6 dezenas paga em cada faixa é outra conta
(etapa 5, depois de conferir as regras atuais da Caixa).
"""

from __future__ import annotations

import argparse
import functools
import sys

import numpy as np
from scipy import stats

from . import bayes, io, megasim, periodo, power, theory, weighted
from .randomness import wilson_ci
from .simulation import simulate_draws

LAST_SEEN = 3091  # concursos > 3091 reservados ao teste prospectivo de H1
CHUNK = 100_000
NAMES = {4: "quadra", 5: "quina", 6: "sena"}


def parse_bet(numbers: list[int]) -> np.ndarray:
    bet = sorted(set(numbers))
    if len(bet) != len(numbers):
        raise ValueError("dezenas repetidas na aposta")
    if not 6 <= len(bet) <= 20:
        raise ValueError("a aposta deve ter de 6 a 20 dezenas")
    if bet[0] < 1 or bet[-1] > 60:
        raise ValueError("as dezenas devem estar entre 1 e 60")
    return np.array(bet)


def count_hits(bet: np.ndarray, n: int, seed: int, log_w: np.ndarray | None = None,
               engine: str = "python") -> np.ndarray:
    """Distribuição de acertos (0..6) em n sorteios simulados.

    engine="go" usa o motor `megasim` (ponderado por Plackett-Luce, mesma
    distribuição do Gumbel-top-k do Python); "python" usa NumPy em blocos.
    """
    if engine == "go":
        w = None if log_w is None else np.exp(log_w - log_w.max())
        return megasim.hits_fixed([bet.tolist()], n, seed, weights=w)[0]
    rng = np.random.default_rng(seed)
    out = np.zeros(7, dtype=np.int64)
    for start in range(0, n, CHUNK):
        size = min(CHUNK, n - start)
        d = simulate_draws(size, rng) if log_w is None else power.gumbel_weighted_draws(size, log_w, rng)
        out += np.bincount(np.isin(d, bet).sum(axis=1), minlength=7)
    return out


def historical_hits(bet: np.ndarray, exclude=()) -> tuple[np.ndarray, int]:
    """Acertos da aposta nos concursos 1..3091, sem os concursos em `exclude`."""
    if isinstance(exclude, int):
        exclude = (exclude,)
    df = io.load_clean()
    df = df[(df["Concurso"] <= periodo.ultimo()) & ~df["Concurso"].isin(list(exclude))]
    d = io.draws(df)
    return np.bincount(np.isin(d, bet).sum(axis=1), minlength=7), len(d)


def contained_draws(bet: np.ndarray) -> list[tuple[int, str]]:
    """Concursos cuja combinação sorteada está inteira dentro da aposta."""
    df = io.load_clean()
    df = periodo.filtrar(df)
    inside = np.isin(io.draws(df), bet).all(axis=1)
    return list(zip(df.loc[inside, "Concurso"].astype(int), df.loc[inside, "Data do Sorteio"]))


def matching_draws(bet: np.ndarray, min_hits: int = 4, exclude=()) -> list[dict]:
    """Concursos (1..3091, sem `exclude`) em que a aposta acertou `min_hits` ou mais dezenas.

    Cada item: concurso, data, dezenas sorteadas, dezenas em comum e nº de acertos,
    do maior acerto para o menor e, dentro de cada faixa, em ordem de concurso.
    """
    df = io.load_clean()
    df = df[(df["Concurso"] <= periodo.ultimo()) & ~df["Concurso"].isin(list(exclude))]
    d = io.draws(df)
    inside = np.isin(d, bet)
    hits = inside.sum(axis=1)
    out = []
    for i in np.flatnonzero(hits >= min_hits):
        out.append({"concurso": int(df["Concurso"].iloc[i]),
                    "data": df["Data do Sorteio"].iloc[i],
                    "sorteadas": [int(x) for x in d[i]],
                    "comuns": [int(x) for x in d[i][inside[i]]],
                    "acertos": int(hits[i])})
    out.sort(key=lambda m: (-m["acertos"], m["concurso"]))
    return out


def drawn_combination(concurso: int) -> tuple[list[int], str]:
    """Dezenas que saíram no concurso e a data (dd/mm/aaaa)."""
    df = io.load_clean().set_index("Concurso")
    if concurso not in df.index:
        raise ValueError(f"concurso {concurso} não está nos dados "
                         f"({df.index.min()}–{df.index.max()})")
    row = df.loc[concurso]
    return [int(row[c]) for c in io.SORTED_COLS], row["Data do Sorteio"]


def bias_weights(seed: int) -> np.ndarray:
    """Pesos de sorteio que reproduzem as médias a posteriori de 1546–3091.

    A calibração leva ~2,5 s; o resultado (60 números) fica guardado na memória do
    processo, para o megasena.geral não calibrar duas vezes.
    """
    return _bias_weights(seed, periodo.ultimo()).copy()


@functools.lru_cache(maxsize=4)
def _bias_weights(seed: int, last: int) -> np.ndarray:
    df = io.load_clean()
    d = io.draws(df[(df["Concurso"] > periodo.SPLIT) & (df["Concurso"] <= last)])
    return power.calibrate_weights(bayes.fit(d).posterior_mean(), seed=seed)


def br(x: float, nd: int = 0) -> str:
    """Número no formato brasileiro."""
    t = f"{x:,.{nd}f}"
    return t.replace(",", "X").replace(".", ",").replace("X", ".")


def sig(x: float, digits: int = 2) -> str:
    """Formato brasileiro com casas decimais suficientes para `digits` algarismos significativos."""
    if x == 0:
        return "0"
    import math
    nd = max(0, digits - 1 - int(math.floor(math.log10(abs(x)))))
    return br(x, nd)


def one_in(p: float) -> str:
    return "nunca" if p <= 0 else f"1 em {br(1 / p)}"


def sim_cell(count: int, n: int) -> str:
    lo, hi = wilson_ci(count, n)
    lo = max(float(lo), 0.0)
    return f"{br(count)} ocorrências ({one_in(count / n)}; IC95% de {one_in(hi)} a {one_in(lo)})"


def draws_per_year() -> tuple[int, int]:
    """(ano, nº de sorteios) do último ano completo nos dados vistos."""
    df = io.load_clean()
    df = periodo.filtrar(df)
    year = int(df["data"].dt.year.max()) - 1
    return year, int((df["data"].dt.year == year).sum())


def years_text(p: float, per_year: int) -> str:
    years = 1 / (p * per_year)
    if years < 1:
        return f"cerca de {br(p * per_year, 1)} vez(es) por ano"
    return f"uma vez a cada {br(years)} anos, em média"


MAX_LISTED = 15  # quadras listadas sem --todas (quinas e senas sempre aparecem todas)


def print_history(bet: np.ndarray, origin: list[tuple[int, str]], show_all: bool) -> None:
    """Bloco "seus números já saíram?": sorteios com 4, 5 ou 6 dezenas em comum."""
    df = io.load_clean()
    seen = periodo.filtrar(df)
    print("\nSEUS NÚMEROS JÁ SAÍRAM EM ALGUM SORTEIO?")
    print(f"   Procurei nos {br(len(seen))} sorteios realizados ({seen['Data do Sorteio'].iloc[0]} a "
          f"{seen['Data do Sorteio'].iloc[-1]}). A ordem das dezenas não importa.")
    origin_ids = {c for c, _ in origin}
    matches = matching_draws(bet, 4)
    for j, title in ((6, "6 em comum (sena)"), (5, "5 em comum (quina)"), (4, "4 em comum (quadra)")):
        group = [m for m in matches if m["acertos"] == j]
        if not group:
            print(f"\n   {title}: nenhum sorteio")
            continue
        n = len(group)
        print(f"\n   {title}: {n} sorteio{'s' if n > 1 else ''}")
        print(f"     {'Concurso':>8s}  {'Data':10s}  {'Números sorteados':17s}   Em comum com a sua aposta")
        shown = group if (j > 4 or show_all) else group[:MAX_LISTED]
        for m in shown:
            drawn = " ".join(f"{x:02d}" for x in m["sorteadas"])
            common = " ".join(f"{x:02d}" for x in m["comuns"])
            note = "   (é exatamente a sua combinação)" if j == 6 and len(bet) == 6 else ""
            print(f"     {m['concurso']:>8d}  {m['data']:10s}  {drawn:17s}   {common}{note}")
        if len(shown) < n:
            print(f"     ... e mais {n - len(shown)}; use --todas para ver todos")
    if not matches:
        print("\n   Nenhum sorteio teve 4 ou mais dos seus números juntos.")


LABEL = {4: "Quadra (4 acertos)", 5: "Quina  (5 acertos)", 6: "Sena   (6 acertos)"}


def main(argv=None, resumo: dict | None = None) -> int:
    """`resumo`, se dado, recebe os números principais (usado por megasena.geral)."""
    ap = argparse.ArgumentParser(prog="python -m megasena.prob", description=__doc__.split("\n\n")[0])
    ap.add_argument("dezenas", type=int, nargs="*")
    ap.add_argument("--concurso", type=int, default=None,
                    help="usa como aposta as dezenas que saíram nesse concurso")
    ap.add_argument("--sims", type=int, default=None,
                    help="sorteios simulados (padrão: 100 milhões com Go, 1 milhão com Python)")
    ap.add_argument("--motor", choices=["auto", "go", "python"], default="auto",
                    help="motor de simulação (auto = Go se disponível)")
    ap.add_argument("--seed", type=int, default=20261127)
    ap.add_argument("--vies", action="store_true", help="inclui o cenário hipotético com viés")
    ap.add_argument("--todas", action="store_true",
                    help=f"lista todas as quadras do histórico (padrão: só as {MAX_LISTED} primeiras)")
    ap.add_argument("--bayes", action="store_true",
                    help="inclui a chance levando o histórico em conta (modelo M4, megasena.preditiva)")
    ap.add_argument("--historico", action="store_true",
                    help="mostra só se os números já saíram em algum sorteio (sem chances nem simulação)")
    periodo.add_argument(ap)
    a = ap.parse_args(argv)
    periodo.apply(a)
    try:
        if a.concurso is not None:
            if a.dezenas:
                ap.error("use dezenas OU --concurso, não os dois")
            numbers, _ = drawn_combination(a.concurso)
        else:
            numbers = a.dezenas
        bet = parse_bet(numbers)
    except ValueError as e:
        ap.error(str(e))
    engine = a.motor if a.motor != "auto" else ("go" if megasim.available() else "python")
    if a.sims is None:
        a.sims = 100_000_000 if engine == "go" else 1_000_000
    k = len(bet)
    p = {j: float(theory.p_hits(k, j)) for j in range(7)}
    year, per_year = draws_per_year()
    out = resumo if resumo is not None else {}
    out.update(bet=bet.tolist(), p=p, per_year=per_year, history={}, bias={})

    print(f"Sua aposta: {' '.join(f'{x:02d}' for x in bet)} ({k} dezenas)")
    origin = contained_draws(bet)
    print_history(bet, origin, a.todas)
    if a.historico:
        return 0
    if origin:
        print("\n   Já ter saído não torna a combinação mais nem menos provável de sair de novo.")
    if k > 6:
        print(f"\nCom {k} dezenas, ela cobre {br(theory.p_sena(k) / theory.p_sena(6))} "
              "combinações de 6 (por isso as chances são maiores).")

    # 1 ---------------------------------------------------------------------
    print("\n1) SUA CHANCE EM CADA CONCURSO (cálculo exato, sorteio justo)")
    for j in (4, 5, 6):
        print(f"   {LABEL[j]}:  {one_in(p[j]):>18s}   ({sig(100 * p[j])}%)")
    print(f"   Não fazer nem quadra:    {br(100 * sum(p[j] for j in range(4)), 2)}% dos concursos")
    print(f"\n   Na prática: jogando essa aposta em todo concurso ({per_year} sorteios em {year}),")
    for j in (4, 5, 6):
        print(f"   - {NAMES[j]}: {years_text(p[j], per_year)}")
    print("   É uma média de longo prazo, não uma previsão: a quadra pode vir amanhã ou")
    print("   demorar muito mais. O sorteio não tem memória.")

    # 2 ---------------------------------------------------------------------
    sims = count_hits(bet, a.sims, a.seed, engine=engine)
    print(f"\n2) CONFERÊNCIA POR SIMULAÇÃO ({br(a.sims)} concursos fictícios, motor {engine})")
    for j in (4, 5, 6):
        exp = a.sims * p[j]
        lo, hi = wilson_ci(int(sims[j]), a.sims)
        ok = "bate com o cálculo" if lo <= p[j] <= hi else "FORA do esperado"
        print(f"   {NAMES[j]:7s}: saiu {br(int(sims[j])):>5s} vezes; o cálculo previa "
              f"{sig(exp):>6s}  → {ok}")
    print("   A simulação serve só para conferir a conta do item 1. Variações pequenas")
    print("   são normais; para eventos raros (sena) ela quase nunca acontece, e tudo bem.")

    # 3 ---------------------------------------------------------------------
    hist, nh = historical_hits(bet, exclude=[c for c, _ in origin])
    print("\n3) ISSO É NORMAL PARA O ACASO?")
    if origin:
        which = ", ".join(str(c) for c, _ in origin)
        print(f"   (o concurso {which} não entra aqui: a aposta veio dele, então ali o acerto não foi acaso)")
    unusual = []
    for j in (4, 5, 6):
        exp = nh * p[j]
        got = int(hist[j])
        pv = stats.binomtest(got, nh, p[j]).pvalue
        if pv < 0.05:
            unusual.append(NAMES[j])
        verdict = "normal" if pv >= 0.05 else "INCOMUM para o acaso"
        times = f"{got} vez" if got == 1 else f"{got} vezes"
        if exp >= 0.5:  # "1 em cada N" só faz sentido com N >= 2
            ref = f"ao acaso, a média seria {sig(exp)} vezes"
        else:
            ref = f"ao acaso, só 1 em cada {br(1 / exp)} apostas como a sua teria tido uma"
        print(f"   {NAMES[j]:6s}: {times:>8s}  ({ref})  → {verdict}")
        out["history"][j] = (got, exp, pv)
    if {"quina", "sena"} & set(unusual):
        print("   Se você montou a aposta a partir de um desses sorteios (ex.: trocando uma")
        print("   dezena), essa quina/sena não é acaso: você escolheu a aposta já sabendo o resultado.")
    print("   Seja como for, o passado não muda a chance dos próximos sorteios.")

    # 4 ---------------------------------------------------------------------
    if a.vies:
        lw = bias_weights(a.seed)
        w = np.exp(lw - lw.max())
        print("\n4) CENÁRIO HIPOTÉTICO: e se o leve desvio visto em 2013–2026 fosse real?")
        print("   (Hipótese H1, NÃO confirmada; o teste usa os concursos 3092–3541.)")
        need_sim = [j for j in (4, 5, 6) if weighted.n_sets(k, j) > weighted.max_sets()]
        exact = [j for j in (4, 5, 6) if j not in need_sim]
        p_exact = dict(zip(exact, weighted.p_hits_many(bet, w, exact)[0])) if exact else {}
        if need_sim:
            # mesmos números aleatórios nos dois cenários (peso igual = uniforme)
            base = count_hits(bet, a.sims, a.seed + 1, np.zeros(60), engine=engine)
            bs = count_hits(bet, a.sims, a.seed + 1, lw, engine=engine)
        for j in (4, 5, 6):
            if j in need_sim:
                if base[j] < 100:
                    print(f"   {NAMES[j]:7s}: poucas ocorrências na simulação para medir (use --sims maior)")
                    continue
                r, how = bs[j] / base[j], "simulado"
            else:
                r, how = p_exact[j] / p[j], "exato"
            out["bias"][j] = r
            print(f"   {NAMES[j]:7s}: chance multiplicada por {br(r, 2)} "
                  f"(1 em {br(1 / (p[j] * r))} em vez de {one_in(p[j])}; {how})")
        print("   Fator perto de 1 = o desvio quase não afeta essa aposta.")

    # 5 ---------------------------------------------------------------------
    if a.bayes:
        from . import preditiva
        d_seen = preditiva.seen_draws()
        p_fair, post = preditiva.posterior(preditiva.log_bf(d_seen), 0.5)
        thetas, _ = preditiva.sample_theta(d_seen, post, 400, np.random.default_rng(preditiva.SEED))
        print("\n5) LEVANDO O HISTÓRICO EM CONTA (média bayesiana entre 'máquina justa' e 'viciada')")
        print(f"   Começando de 50% de chance de a máquina ser justa, o histórico leva a "
              f"{br(100 * p_fair)}%.")
        for j in (6, 5):
            r = preditiva.bet_factors(bet.tolist(), thetas, j)
            if r is None:
                print(f"   {NAMES[j]:7s}: cálculo exato caro demais para {k} dezenas")
                continue
            mix = p_fair + (1 - p_fair) * r.mean()
            print(f"   {NAMES[j]:7s}: 1 em {br(1 / (p[j] * mix))} em vez de {one_in(p[j])} (fator {br(mix, 3)})")
        print("   Exploratório (as frequências já tinham sido vistas). Detalhes: python -m megasena.preditiva")

    print(f"\nRESUMO: qualquer aposta de {k} dezenas tem exatamente essas chances num sorteio")
    print("justo. Escolher dezenas \"quentes\", \"atrasadas\" ou de datas não muda nada.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
