"""Probabilidade de uma aposta levando o histórico em conta (modelo M4, ver reports/hipoteses.md).

Uso:
    python -m megasena.preditiva 3 14 15 32 47 59
    python -m megasena.preditiva 3 14 15 32 47 59 --quadra    # força a quadra sem o Go (~6 min)
    python -m megasena.preditiva --validar                     # calibração do método

Média bayesiana de modelos:
  M0       sorteio justo;
  M1(τ, A) justo até o concurso τ−1; de τ em diante, pesos θ ~ Dirichlet(A/60) e
           sorteio Plackett-Luce. τ (ponto de mudança) e A (quão perto de justo)
           são incógnitas com priori uniforme numa grade.
A resposta é P(M0 | dados)·P₀ + P(M1 | dados)·E[P(aposta | θ)], em que P₀ é a chance
no sorteio justo. Concursos 1–3091 apenas.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
from scipy.special import gammaln, logsumexp

from . import io, periodo, theory, weighted

LAST_SEEN = 3091
TAUS = np.arange(1, 3052, 50)          # 1, 51, …, 3051
AS = np.logspace(3, 7, 17)             # 10³ … 10⁷, 4 por década
C = theory.chi2_scale()                # ≈ 0,915: correção da amostragem sem reposição
SEED = 20261128
NAMES = {4: "quadra", 5: "quina", 6: "sena"}


def seen_draws() -> np.ndarray:
    df = io.load_clean()
    return io.draws(periodo.filtrar(df))


def suffix_counts(d: np.ndarray) -> np.ndarray:
    """Frequências de cada dezena do concurso τ em diante, para cada τ da grade (len(TAUS)×60)."""
    pres = np.zeros((len(d), 60))
    np.put_along_axis(pres, d - 1, 1.0, axis=1)
    tail = np.cumsum(pres[::-1], axis=0)[::-1]  # tail[i] = soma das linhas i..N−1
    return np.array([tail[t - 1] if t - 1 < len(d) else np.zeros(60) for t in TAUS])


def log_bf(d: np.ndarray) -> np.ndarray:
    """log do fator de Bayes M1(τ, A) contra M0, matriz len(TAUS)×len(AS).

    O trecho antes de τ é justo nos dois modelos e se cancela. No trecho depois de τ:
    Dirichlet-multinomial(c·f | A/60) contra multinomial(c·f | 1/60), sem o
    coeficiente multinomial (igual nos dois).
    """
    f = C * suffix_counts(d)                     # T×60
    tot = f.sum(axis=1)[:, None]                 # T×1
    a = AS[None, :]                              # 1×K
    alpha = a / 60
    dm = (gammaln(a) - gammaln(tot + a)
          + (gammaln(f[:, :, None] + alpha[:, None, :]) - gammaln(alpha[:, None, :])).sum(axis=1))
    mult = -tot * np.log(60)
    return dm - mult


def posterior(lbf: np.ndarray, prior_fair: float) -> tuple[float, np.ndarray]:
    """(P(M0 | dados), matriz P(τ, A | dados, M1)) com priori uniforme em (τ, A)."""
    log_m1 = logsumexp(lbf) - np.log(lbf.size)   # log BF médio de M1 contra M0
    log_odds_fair = np.log(prior_fair) - np.log1p(-prior_fair) - log_m1
    p_fair = float(1 / (1 + np.exp(-log_odds_fair)))
    post = np.exp(lbf - logsumexp(lbf))
    return p_fair, post


def sample_theta(d: np.ndarray, post: np.ndarray, n: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """n amostras conjuntas (τ, A, θ) da posterior de M1. Devolve (θ n×60, índices τ)."""
    f = C * suffix_counts(d)
    flat = rng.choice(post.size, size=n, p=post.ravel())
    ti, ai = np.unravel_index(flat, post.shape)
    thetas = np.array([rng.dirichlet(AS[k] / 60 + f[t]) for t, k in zip(ti, ai)])
    return thetas, ti


def bet_factors(bet, thetas: np.ndarray, hits: int) -> np.ndarray | None:
    """P(acertar `hits`) sob cada θ, dividida pela chance no sorteio justo. None se caro demais.

    Cálculo exato no motor Go (megaenum -acertos) se disponível; senão, em Python.
    """
    if weighted.n_sets(len(bet), hits) > weighted.max_sets():
        return None
    p0 = float(theory.p_hits(len(bet), hits))
    return weighted.p_hits_many(bet, thetas, [hits])[:, 0] / p0


def p_fair_of(d: np.ndarray, prior_fair: float = 0.5) -> float:
    return posterior(log_bf(d), prior_fair)[0]


def validate(fair_reps: int = 200, biased_reps: int = 50) -> dict:
    """Calibração registrada: P(M0 | dados) em históricos justos e em históricos com o viés de H1."""
    from .power import gumbel_weighted_draws
    from .prob import bias_weights
    from .simulation import simulate_draws
    n = LAST_SEEN
    rng = np.random.default_rng(20261129)
    fair = np.array([p_fair_of(np.sort(simulate_draws(n, rng), axis=1)) for _ in range(fair_reps)])
    lw = bias_weights(20261127)
    rng = np.random.default_rng(20261130)
    biased = []
    for _ in range(biased_reps):
        before = simulate_draws(1545, rng)
        after = gumbel_weighted_draws(n - 1545, lw, rng)
        biased.append(p_fair_of(np.sort(np.vstack([before, after]), axis=1)))
    return {"fair": fair, "biased": np.array(biased)}


def br(x: float, nd: int = 0) -> str:
    t = f"{x:,.{nd}f}"
    return t.replace(",", "X").replace(".", ",").replace("X", ".")


def sig(x: float, digits: int = 2) -> str:
    if x == 0:
        return "0"
    nd = max(0, digits - 1 - int(np.floor(np.log10(abs(x)))))
    return br(x, nd)


def main(argv=None, resumo: dict | None = None) -> int:
    """`resumo`, se dado, recebe os números principais (usado por megasena.geral)."""
    ap = argparse.ArgumentParser(prog="python -m megasena.preditiva", description=__doc__.split("\n\n")[0])
    ap.add_argument("dezenas", type=int, nargs="*")
    ap.add_argument("--prior-justo", type=float, default=0.5,
                    help="probabilidade a priori de a máquina ser justa (registrado: 0,5; sensibilidade 0,9 e 0,99)")
    ap.add_argument("--amostras", type=int, default=400)
    ap.add_argument("--quadra", action="store_true", help="inclui a quadra mesmo sem o motor Go (lento: ~1 s por amostra); com o Go ela já entra")
    ap.add_argument("--validar", action="store_true", help="roda a calibração do método")
    periodo.add_argument(ap)
    a = ap.parse_args(argv)
    periodo.apply(a)

    if a.validar:
        v = validate()
        print("VALIDAÇÃO DO MÉTODO (registrada em reports/hipoteses.md)")
        f, b = v["fair"], v["biased"]
        print(f"   {len(f)} históricos JUSTOS: P(justo | dados) mediana {br(np.median(f), 3)}; "
              f"abaixo de 0,5 em {br(100 * np.mean(f < 0.5))}%")
        print(f"   {len(b)} históricos COM O VIÉS DE H1: P(justo | dados) mediana {br(np.median(b), 3)}; "
              f"abaixo de 0,5 em {br(100 * np.mean(b < 0.5))}% (taxa de detecção)")
        print("   Calibrado" if np.median(f) >= 0.5 else "   DESCALIBRADO: não interpretar o resultado real")
        return 0

    d = seen_draws()
    lbf = log_bf(d)
    p_fair, post = posterior(lbf, a.prior_justo)
    out = resumo if resumo is not None else {}
    out.update(p_fair=p_fair, factors={})
    print(f"O QUE O HISTÓRICO DIZ SOBRE A MÁQUINA ({br(len(d))} sorteios, {periodo.rotulo()})")
    for pr in sorted({0.5, 0.9, 0.99, a.prior_justo}):
        pf = posterior(lbf, pr)[0]
        mark = "  ← usado abaixo" if pr == a.prior_justo else ""
        print(f"   Se antes de olhar você achava {br(100 * pr)}% provável que a máquina fosse justa,"
              f" depois de olhar: {br(100 * pf, 1)}%{mark}")
    p_tau = post.sum(axis=1)
    top = np.argsort(-p_tau)[:3]
    print("   Se houver viés, onde ele começaria (mais prováveis): "
          + ", ".join(f"concurso {TAUS[i]} ({br(100 * p_tau[i])}%)" for i in top))
    i1151 = int(np.flatnonzero(TAUS == 1151)[0])
    print(f"   Perto da troca para globo único (concurso 1140, segundo fonte secundária): "
          f"{br(100 * p_tau[i1151], 1)}% (seria {br(100 / len(TAUS), 1)}% se os dados não dissessem nada)")
    p_a = post.sum(axis=0)
    a_med = AS[np.searchsorted(np.cumsum(p_a), 0.5)]
    sd_pp = 100 * 6 * np.sqrt((1 / 60) * (59 / 60) / (a_med + 1))
    print(f"   Tamanho típico do viés, se existir: desvio de ~{sig(sd_pp)} ponto percentual na chance de cada dezena")

    if not a.dezenas:
        return 0
    try:
        from .prob import parse_bet
        bet = parse_bet(a.dezenas).tolist()
    except ValueError as e:
        ap.error(str(e))
    k = len(bet)
    rng = np.random.default_rng(SEED)
    thetas, _ = sample_theta(d, post, a.amostras, rng)
    print(f"\nSUA APOSTA: {' '.join(f'{x:02d}' for x in bet)} ({k} dezenas), {a.amostras} amostras da posterior")
    with_quadra = a.quadra or weighted.go_available()  # no Go a quadra leva < 1 s
    for j in ((6, 5, 4) if with_quadra else (6, 5)):
        r = bet_factors(bet, thetas, j)
        p0 = float(theory.p_hits(k, j))
        if r is None:
            print(f"   {NAMES[j]:6s}: cálculo exato caro demais para {k} dezenas")
            continue
        lo, hi = np.percentile(r, [5, 95])
        mix = p_fair + (1 - p_fair) * r.mean()
        out["factors"][j] = mix
        print(f"   {NAMES[j]:6s}: sorteio justo 1 em {br(1 / p0)}; levando o histórico em conta "
              f"1 em {br(1 / (p0 * mix))} (fator {br(mix, 3)})")
        print(f"           se houver viés: fator {br(r.mean(), 3)} (90% entre {br(lo, 2)} e {br(hi, 2)})")
    if not with_quadra:
        print("   (quadra: use --quadra; leva alguns minutos)")
    print("\nFator 1 = o histórico não muda nada. Este modelo é exploratório: as frequências já")
    print("tinham sido vistas. O teste que decide é o de H1, nos concursos 3092–3541.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
