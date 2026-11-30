"""Mega da Virada: os números sorteados têm algum padrão? (análise exploratória)

Uso:
    python -m megasena.virada [--reps 100000] [--seed 20261128]

Duas perguntas diferentes:
  1. O SORTEIO da Virada foge do acaso? Cada estatística das 18 edições (frequência
     das dezenas, soma, ímpares, baixas, dezenas até 31, consecutivas, repetição
     entre edições) é comparada com `reps` conjuntos simulados de 18 sorteios justos,
     com correção de Benjamini-Hochberg para os vários testes.
  2. Os APOSTADORES da Virada têm padrão? Índices de popularidade a partir do número
     de ganhadores, que não dependem do volume de apostas:
       índice da sena  = (ganhadores 6 / ganhadores 4) ÷ (P(6) / P(4))
       índice da quina = (ganhadores 5 / ganhadores 4) ÷ (P(5) / P(4))
     Valor 1 = a combinação sorteada foi tão jogada quanto uma combinação típica;
     acima de 1 = foi mais jogada (o prêmio é dividido com mais gente). As P são as
     de uma aposta simples; apostas com mais dezenas também entram nas contagens
     de ganhadores, então os índices são aproximados (regras de rateio: etapa 5).

Tudo aqui é exploratório: as 18 edições são poucas e nada foi pré-registrado.
"""

from __future__ import annotations

import argparse
import sys
from math import comb

import numpy as np
from scipy import stats

from . import io, periodo, theory
from .randomness import benjamini_hochberg
from .simulation import simulate_draws

LAST_SEEN = 3091  # concursos > 3091 reservados ao teste prospectivo de H1

DATE_MAX = 31  # dezenas que podem ser dia do mês
P4, P5, P6 = (float(theory.p_hits(6, j)) for j in (4, 5, 6))


def seen(df):
    """Só os concursos até periodo.ultimo() (3091, salvo no modo --tudo)."""
    return periodo.filtrar(df).reset_index(drop=True)


def virada_draws(df=None):
    df = seen(io.load_clean()) if df is None else df
    v = df[df["virada"]].reset_index(drop=True)
    return v, io.draws(v)


def statistics(d: np.ndarray) -> dict[str, np.ndarray]:
    """Estatísticas de um ou vários conjuntos de sorteios; d tem forma (..., n, 6), ordenado."""
    pres = np.zeros(d.shape[:-1] + (61,), dtype=bool)
    np.put_along_axis(pres, d, True, axis=-1)
    pres = pres[..., 1:]
    n = d.shape[-2]
    freq = pres.sum(axis=-2)
    e = n * 0.1
    return {
        "qui² das frequências": ((freq - e) ** 2 / e).sum(axis=-1),
        "maior frequência de uma dezena": freq.max(axis=-1).astype(float),
        "soma média": d.sum(axis=-1).mean(axis=-1),
        "ímpares por sorteio": (d % 2).sum(axis=-1).mean(axis=-1),
        "baixas (1–30) por sorteio": (d <= 30).sum(axis=-1).mean(axis=-1),
        f"dezenas até {DATE_MAX} por sorteio": (d <= DATE_MAX).sum(axis=-1).mean(axis=-1),
        "sorteios com consecutivas": (np.diff(d, axis=-1) == 1).any(axis=-1).mean(axis=-1),
        "repetidas da Virada anterior": (pres[..., 1:, :] & pres[..., :-1, :]).sum(axis=-1).mean(axis=-1),
    }


SIM_CHUNK = 5_000  # conjuntos simulados por bloco (~45 MB); o resultado não depende do bloco
UPPER_ONLY = {"qui² das frequências", "maior frequência de uma dezena"}


def draw_tests(d: np.ndarray, reps: int, seed: int) -> list[dict]:
    """Compara cada estatística com `reps` conjuntos de len(d) sorteios justos."""
    rng = np.random.default_rng(seed)
    obs, parts = statistics(d), []
    for start in range(0, reps, SIM_CHUNK):  # em blocos: 100 mil conjuntos de uma vez = 1,8 GB
        m = min(SIM_CHUNK, reps - start)
        parts.append(statistics(np.sort(simulate_draws(m * len(d), rng), axis=1).reshape(m, len(d), 6)))
    null = {name: np.concatenate([p[name] for p in parts]) for name in obs}
    rows = []
    for name, t in obs.items():
        t = float(t)
        upper = (np.sum(null[name] >= t - 1e-12) + 1) / (reps + 1)
        lower = (np.sum(null[name] <= t + 1e-12) + 1) / (reps + 1)
        p = upper if name in UPPER_ONLY else min(1.0, 2 * min(upper, lower))
        rows.append({"nome": name, "observado": t, "media_acaso": float(null[name].mean()),
                     "p90": np.percentile(null[name], [5, 95]), "p": float(p)})
    q = benjamini_hochberg(np.array([r["p"] for r in rows]))
    for r, qi in zip(rows, q):
        r["q"] = float(qi)
    return rows


def popularity(df) -> "pd.DataFrame":
    """Índices de popularidade por concurso (só onde houve ganhadores de quadra)."""
    g4 = df["Ganhadores 4 acertos"].astype(float)
    out = df[["Concurso", "Data do Sorteio"]].copy()
    out["sorteio"] = [" ".join(f"{x:02d}" for x in r) for r in io.draws(df)]
    out["ganhadores_6"] = df["Ganhadores 6 acertos"].astype(int)
    out["ganhadores_5"] = df["Ganhadores 5 acertos"].astype(int)
    out["ganhadores_4"] = g4.astype(int)
    out["ate_31"] = (io.draws(df) <= DATE_MAX).sum(axis=1)
    out["indice_sena"] = df["Ganhadores 6 acertos"] / g4 / (P6 / P4)
    out["indice_quina"] = df["Ganhadores 5 acertos"] / g4 / (P5 / P4)
    return out[g4 > 0]


def br(x: float, nd: int = 0) -> str:
    t = f"{x:,.{nd}f}"
    return t.replace(",", "X").replace(".", ",").replace("X", ".")


def fmt(x: float) -> str:
    return br(x, 0) if abs(x) >= 100 else br(x, 2)


def min_detectable_bias(n_draws: int, alpha: float = 0.05 / 60, power: float = 0.8) -> float:
    """Menor p de uma dezena (acima de 10%) detectável com `n_draws` sorteios (aproximação normal)."""
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    p = 0.1
    for _ in range(50):  # resolve (p−0,1)·√n = za·√(0,09) + zb·√(p(1−p))
        p = 0.1 + (za * 0.3 + zb * np.sqrt(p * (1 - p))) / np.sqrt(n_draws)
    return float(p)


def main(argv=None, resumo: dict | None = None) -> int:
    """`resumo`, se dado, recebe os números principais (usado por megasena.geral)."""
    ap = argparse.ArgumentParser(prog="python -m megasena.virada", description=__doc__.split("\n\n")[0])
    ap.add_argument("--reps", type=int, default=100_000, help="conjuntos simulados de 18 sorteios justos")
    ap.add_argument("--seed", type=int, default=20261128)
    periodo.add_argument(ap)
    a = ap.parse_args(argv)
    periodo.apply(a)

    df = seen(io.load_clean())
    v, d = virada_draws(df)
    n = len(d)
    print(f"MEGA DA VIRADA: {n} edições ({v['Data do Sorteio'].iloc[0]} a {v['Data do Sorteio'].iloc[-1]})")
    for _, r in v.iterrows():
        print(f"   {int(r['Concurso']):>4d}  {r['Data do Sorteio']}  "
              + " ".join(f"{int(r[c]):02d}" for c in io.SORTED_COLS))

    # 1 ---------------------------------------------------------------------
    freq = np.bincount(d.ravel(), minlength=61)[1:]
    print(f"\n1) O SORTEIO DA VIRADA FOGE DO ACASO? ({br(a.reps)} conjuntos de {n} sorteios justos, seed {a.seed})")
    order = np.argsort(-freq, kind="stable")
    top = [(int(i) + 1, int(freq[i])) for i in order[:6]]
    print(f"   Dezenas que mais saíram: " + ", ".join(f"{b:02d} ({c}x)" for b, c in top)
          + f"; esperado {br(n * 0.1, 1)}x cada.")
    never = [i + 1 for i in range(60) if freq[i] == 0]
    print(f"   Nunca saíram na Virada: {len(never)} dezenas ({' '.join(f'{x:02d}' for x in never)}).")
    print(f"   Ao acaso, com {n * 6} bolas, o esperado é {br(60 * 0.9 ** n, 1)} dezenas nunca sorteadas.\n")
    champs = " e ".join(f"{b:02d}" for b, c in top if c == top[0][1])
    labels = {
        "qui² das frequências": "Desequilíbrio entre as dezenas (qui²)",
        "maior frequência de uma dezena": f"Vezes que a dezena campeã saiu ({champs})",
        "soma média": "Soma das 6 dezenas (média)",
        "ímpares por sorteio": "Dezenas ímpares por sorteio (média)",
        "baixas (1–30) por sorteio": "Dezenas de 1 a 30 por sorteio (média)",
        f"dezenas até {DATE_MAX} por sorteio": f"Dezenas de 1 a {DATE_MAX} por sorteio (média)",
        "sorteios com consecutivas": "Sorteios com 2 dezenas seguidas (%)",
        "repetidas da Virada anterior": "Dezenas repetidas da Virada anterior (média)",
    }
    print("   Cada linha: o valor nas 18 Viradas, o valor médio em 18 sorteios justos, a faixa")
    print("   onde caem 90% dos conjuntos justos, e o p (abaixo de 0,05 seria suspeito).")
    print(f"\n   {'O que foi medido':45s} {'Virada':>7s} {'Acaso':>7s} {'90% do acaso':>14s} {'p':>5s} {'q (BH)':>6s}")
    rows = draw_tests(d, a.reps, a.seed)
    for r in rows:
        lo, hi = r["p90"]
        pct = r["nome"] == "sorteios com consecutivas"
        f = (lambda x: br(100 * x) + "%") if pct else fmt
        print(f"   {labels[r['nome']]:45s} {f(r['observado']):>7s} {f(r['media_acaso']):>7s} "
              f"{f(lo) + ' a ' + f(hi):>14s} {br(r['p'], 2):>5s} {br(r['q'], 2):>6s}")
    flagged = [r["nome"] for r in rows if r["q"] < 0.05]
    if resumo is not None:
        resumo.update(n=n, flagged=[labels[f] for f in flagged], min_q=min(r["q"] for r in rows))
    if flagged:
        print(f"   Depois da correção BH, fogem do acaso: {', '.join(flagged)}.")
    else:
        print("   Depois da correção BH, nenhuma estatística foge do acaso.")
    md = min_detectable_bias(n)
    print(f"\n   Poder: com só {n} sorteios, uma dezena só seria detectada (Bonferroni, 80% de poder)")
    print(f"   se saísse em uns {br(100 * md)}% das Viradas em vez de 10%. Um viés pequeno, como o")
    print("   investigado em H1, é invisível aqui: \"nenhum padrão\" quer dizer \"nada grande\".")

    # 2 ---------------------------------------------------------------------
    pop = popularity(df)
    pv = pop[pop["Concurso"].isin(v["Concurso"])]
    regular = pop[~pop["Concurso"].isin(v["Concurso"])]
    print("\n2) OS APOSTADORES DA VIRADA TÊM PADRÃO? (popularidade da combinação sorteada)")
    print("   Índice perto de 1 = combinação jogada como uma típica; 3 = umas três vezes mais.")
    print(f"   (Apostas de mais dezenas puxam os índices típicos um pouco para baixo: mediana nas")
    print(f"   Viradas {br(pv['indice_sena'].median(), 2)} na sena e {br(pv['indice_quina'].median(), 2)} na quina; "
          f"nos concursos regulares, {br(regular['indice_quina'].median(), 2)} na quina.)")
    print(f"   {'Concurso':>8s}  {'Sorteio':17s}  {'até 31':>6s}  {'Ganh. 6':>7s}  {'Ganh. 5':>7s}  "
          f"{'Índ. sena':>9s}  {'Índ. quina':>10s}")
    for _, r in pv.iterrows():
        print(f"   {int(r['Concurso']):>8d}  {r['sorteio']:17s}  {int(r['ate_31']):>6d}  "
              f"{br(r['ganhadores_6']):>7s}  {br(r['ganhadores_5']):>7s}  "
              f"{br(r['indice_sena'], 2):>9s}  {br(r['indice_quina'], 2):>10s}")
    rho, prho = stats.spearmanr(pv["ate_31"], pv["indice_quina"])
    print(f"\n   Dezenas até {DATE_MAX} × índice da quina, nas Viradas: Spearman {br(rho, 2)} (p = {br(prho, 3)}).")
    rho_r, prho_r = stats.spearmanr(regular["ate_31"], regular["indice_quina"])
    if resumo is not None:
        resumo.update(spearman_regular=(float(rho_r), float(prho_r)))
    print(f"   O mesmo nos {br(len(regular))} concursos regulares: Spearman {br(rho_r, 2)} "
          f"({'p = ' + br(prho_r, 3) if prho_r >= 0.001 else 'p < 0,001'}).")
    by = regular.groupby("ate_31")["indice_quina"].median()
    print("   Índice da quina mediano nos concursos regulares, por nº de dezenas até 31: "
          + ", ".join(f"{k}: {br(val, 2)}" for k, val in by.items()))
    print("   Isso mede o comportamento de quem aposta, não o sorteio: combinações com datas")
    print("   saem com a mesma chance, mas dividem o prêmio com mais gente.")

    print("\nRESUMO: o sorteio da Virada não mostra padrão (com o pouco que 18 edições permitem")
    print("ver); o padrão que aparece é dos apostadores. Exploratório, nada pré-registrado.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
