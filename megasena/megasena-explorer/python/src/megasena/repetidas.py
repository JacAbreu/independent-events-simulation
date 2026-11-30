"""Grupos de dezenas (pares, ternos, quadras, quinas) que mais se repetiram nos sorteios.

Uso:
    python -m megasena.repetidas                # quadras (padrão)
    python -m megasena.repetidas --faixa 5      # quinas
    python -m megasena.repetidas --faixa 2 --top 20

Para cada grupo de `faixa` dezenas, conta em quantos sorteios (concursos 1–3091)
todas saíram juntas, em qualquer ordem. Mostra os campeões com os concursos em
que saíram e compara a distribuição das contagens com históricos simulados de
sorteios justos (mesmo número de concursos, seed fixa).

Lembrete: com dezenas de milhares de grupos, algum sempre será o campeão. Repetir
no passado não torna o grupo mais provável no próximo sorteio.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from itertools import combinations
from math import comb

import numpy as np

from . import io, periodo
from .simulation import simulate_draws

LAST_SEEN = 3091  # concursos > 3091 reservados ao teste prospectivo de H1
NAMES = {2: "par", 3: "terno", 4: "quadra", 5: "quina"}
FEMININE = {4, 5}
PLURAL = {2: "pares", 3: "ternos", 4: "quadras", 5: "quinas"}
_BIT = np.uint64(1) << np.arange(61, dtype=np.uint64)  # _BIT[b] = 2^b, dezenas 1..60


def subset_masks(d: np.ndarray, size: int) -> np.ndarray:
    """Matriz N×C(6,size): cada grupo de `size` dezenas de cada sorteio como máscara de bits."""
    idx = np.array(list(combinations(range(6), size)))
    return _BIT[d[:, idx]].sum(axis=2, dtype=np.uint64)


def mask_to_numbers(mask: int) -> list[int]:
    return [b for b in range(1, 61) if mask >> b & 1]


def count_table(d: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """(máscaras distintas, nº de sorteios em que cada uma saiu)."""
    return np.unique(subset_masks(d, size).ravel(), return_counts=True)


def count_distribution(d: np.ndarray, size: int) -> Counter:
    """{k: nº de grupos que saíram exatamente k vezes}, para k ≥ 1."""
    _, counts = count_table(d, size)
    return Counter(counts.tolist())


def top_groups(df, size: int, top: int) -> list[dict]:
    """Os grupos que mais saíram: todos os empatados no máximo, ou os `top` primeiros se forem mais.

    Cada item: dezenas, vezes e lista de (concurso, data, dezenas sorteadas).
    """
    d = io.draws(df)
    masks = subset_masks(d, size)
    uniq, counts = np.unique(masks.ravel(), return_counts=True)
    n_max = int((counts == counts.max()).sum())
    n_show = max(top, n_max) if top else n_max
    order = np.argsort(-counts, kind="stable")
    cut = counts[order[n_show - 1]]  # inclui todos os empatados na última posição listada
    chosen = sorted(np.flatnonzero(counts >= cut),
                    key=lambda i: (-counts[i], mask_to_numbers(int(uniq[i]))))
    conc = df["Concurso"].astype(int).to_numpy()
    dates = df["Data do Sorteio"].to_numpy()
    out = []
    for i in chosen:
        rows = np.flatnonzero((masks == uniq[i]).any(axis=1))
        out.append({"dezenas": mask_to_numbers(int(uniq[i])), "vezes": int(counts[i]),
                    "sorteios": [(int(conc[r]), str(dates[r]), d[r].tolist()) for r in rows]})
    return out


def null_distribution(n_draws: int, size: int, sims: int, seed: int) -> tuple[np.ndarray, list[Counter]]:
    """Máximo e distribuição das contagens em `sims` históricos simulados de sorteios justos.

    A seed fixa faz o resultado ser o mesmo a cada execução.
    """
    rng = np.random.default_rng(seed)
    maxima, dists = [], []
    for _ in range(sims):
        s = np.sort(simulate_draws(n_draws, rng), axis=1)
        _, counts = count_table(s, size)
        maxima.append(int(counts.max()))
        dists.append(Counter(counts.tolist()))
    return np.array(maxima), dists


def br(x: float, nd: int = 0) -> str:
    t = f"{x:,.{nd}f}"
    return t.replace(",", "X").replace(".", ",").replace("X", ".")


def main(argv=None, resumo: dict | None = None) -> int:
    """`resumo`, se dado, recebe os números principais (usado por megasena.geral)."""
    ap = argparse.ArgumentParser(prog="python -m megasena.repetidas", description=__doc__.split("\n\n")[0])
    ap.add_argument("--faixa", type=int, choices=[2, 3, 4, 5], default=4,
                    help="tamanho do grupo: 2 pares, 3 ternos, 4 quadras (padrão), 5 quinas")
    ap.add_argument("--top", type=int, default=0,
                    help="quantos grupos listar (padrão: todos os empatados no máximo)")
    ap.add_argument("--sims", type=int, default=200, help="históricos simulados para comparação")
    ap.add_argument("--seed", type=int, default=20261128)
    periodo.add_argument(ap)
    a = ap.parse_args(argv)
    periodo.apply(a)
    size = a.faixa

    df = io.load_clean()
    df = periodo.filtrar(df).reset_index(drop=True)
    d = io.draws(df)
    n = len(d)
    possible = comb(60, size)
    per_draw = comb(6, size)

    print(f"{PLURAL[size].upper()} QUE MAIS SAÍRAM ({br(n)} sorteios, {df['Data do Sorteio'].iloc[0]} "
          f"a {df['Data do Sorteio'].iloc[-1]}; a ordem não importa)")
    print(f"   Cada sorteio tem {per_draw} {PLURAL[size] if per_draw > 1 else NAMES[size]}; "
          f"existem {br(possible)} {PLURAL[size]} possíveis.")

    fem = size in FEMININE
    tied_word = "empatadas" if fem else "empatados"
    best = top_groups(df, size, a.top)
    mx = best[0]["vezes"]
    n_tied = sum(g["vezes"] == mx for g in best)
    print(f"\n   O máximo foi {mx} vezes" + (f", com {n_tied} {PLURAL[size]} {tied_word}." if n_tied > 1 else "."))
    if size == 2:  # pares saem dezenas de vezes; listar os concursos não ajuda
        print()
        for g in best:
            print(f"   {' '.join(f'{x:02d}' for x in g['dezenas'])}  — {g['vezes']} vezes")
    else:
        for g in best:
            print(f"\n   {' '.join(f'{x:02d}' for x in g['dezenas'])}  — {g['vezes']} vezes")
            for c, date, drawn in g["sorteios"]:
                print(f"     concurso {c:>4d}  {date}  {' '.join(f'{x:02d}' for x in drawn)}")

    dist = count_distribution(d, size)
    maxima, dists = null_distribution(n, size, a.sims, a.seed)
    print(f"\nISSO É NORMAL PARA O ACASO? ({a.sims} históricos simulados de {br(n)} sorteios justos, seed {a.seed})")
    if size == 2:
        print(f"   Ao acaso, cada par sai em média {br(n * comb(58, 4) / comb(60, 6), 1)} vezes.")
    else:
        print(f"   {'Saiu quantas vezes':>18s}   {'Nº de ' + PLURAL[size]:>14s}   {'Média ao acaso':>14s}")
        observed_zero = possible - sum(dist.values())
        null_zero = np.mean([possible - sum(c.values()) for c in dists])
        print(f"   {0:>18d}   {br(observed_zero):>14s}   {br(null_zero):>14s}")
        for k in sorted(set(dist) | {k for c in dists for k in c}):
            m = np.mean([c.get(k, 0) for c in dists])
            if dist.get(k, 0) == 0 and m < 0.05:
                continue
            print(f"   {k:>18d}   {br(dist.get(k, 0)):>14s}   {br(m, 1):>14s}")
    lo, med, hi = np.percentile(maxima, [5, 50, 95])
    print(f"\n   Num sorteio justo, o campeão costuma sair {br(med)} vezes "
          f"(90% dos históricos entre {br(lo)} e {br(hi)}).")
    p_max = (np.sum(maxima >= mx) + 1) / (a.sims + 1)
    print(f"   Chance de o campeão chegar a {mx} vezes ou mais: {br(100 * p_max)}%  → "
          f"{'normal para o acaso' if p_max >= 0.05 else 'INCOMUM para o acaso'}")
    n_top_obs = sum(v for k, v in dist.items() if k >= mx)
    n_top_null = np.array([sum(v for k, v in c.items() if k >= mx) for c in dists])
    p_top = (np.sum(n_top_null >= n_top_obs) + 1) / (a.sims + 1)
    print(f"   {PLURAL[size].capitalize()} com {mx} vezes ou mais: {n_top_obs} "
          f"(ao acaso, média {br(n_top_null.mean(), 1)}); chance de {n_top_obs} ou mais: "
          f"{br(100 * p_top)}%  → {'normal para o acaso' if p_top >= 0.05 else 'INCOMUM para o acaso'}")
    if resumo is not None:
        resumo.update(size=size, max=mx, n_tied=n_tied, p_max=p_max, n_top=n_top_obs, p_top=p_top)
    print("   (Exploratório: são 4 faixas × 2 perguntas olhadas depois de ver os dados; entre 8")
    print("   testes, um 'incomum' a 5% aparece por acaso em cerca de 1 de cada 3 vezes.)")
    which = (f"essas {PLURAL[size]}" if fem else f"esses {PLURAL[size]}") if n_tied > 1 else \
            (f"essa {NAMES[size]}" if fem else f"esse {NAMES[size]}")
    print(f"\n   Ter saído mais no passado não torna {which} mais "
          f"{'prováveis' if n_tied > 1 else 'provável'} no próximo sorteio.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
