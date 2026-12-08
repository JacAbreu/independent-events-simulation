"""Conjuntos de apostas de 6 dezenas: montar e comparar.

Uso:
    python -m megasena.apostas escolher            # 20 apostas pelos critérios da pesquisa
    python -m megasena.apostas escolher --n 2 --dezenas 9 --saida apostas_9.txt
    python -m megasena.apostas quadras             # montagens a partir das quadras que mais saíram
    python -m megasena.apostas avaliar "02 10 13 27 41 53" "04 18 21 35 37 38" ...
    python -m megasena.apostas avaliar "02 10 13 27 41 53/04 18 21 35 37 38"

Para cada conjunto de apostas mostra:
  - sena num sorteio justo: exata; com apostas distintas é sempre n / 50.063.860;
  - sena no cenário HIPOTÉTICO com viés (o mesmo de `prob --vies`): exata, soma das
    chances de cada aposta (são eventos disjuntos);
  - chance de alguma aposta fazer quadra ou mais / quina ou mais: por simulação
    (padrão 2 milhões de sorteios, seed fixa, os mesmos sorteios para todos os
    conjuntos, então as diferenças entre eles são mais precisas que o erro de cada um);
  - estrutura: dezenas usadas, maior sobreposição entre duas apostas, dezenas até 31.

`escolher` segue os achados da pesquisa:
  1. espalhar: duas apostas têm no máximo 2 dezenas em comum (mais prêmios menores);
  2. pouco populares: no máximo 2 dezenas até 31 e nada de 3 consecutivas, porque os
     apostadores preferem datas (virada: Spearman 0,19, p < 0,001), e quem acerta uma
     combinação popular divide o prêmio;
  3. entre as que cumprem 1 e 2, as de maior chance no cenário com viés: num sorteio
     justo isso não custa nada (toda aposta tem a mesma chance).

Nada disso aumenta a chance de sena num sorteio justo, e o valor esperado de qualquer
aposta é negativo. O viés é uma hipótese (H1) ainda não confirmada; o teste usa os
concursos 3092–3541. Só os concursos 1–3091 entram nos cálculos, salvo com --tudo.
"""

from __future__ import annotations

import argparse
import itertools
import re
import sys
from math import comb

import numpy as np

from . import io, periodo, power, repetidas, weighted
from .prob import bias_weights, br
from .simulation import simulate_draws

TOTAL = comb(60, 6)
SEED_BIAS = 20261127   # mesma calibração de `prob --vies` e `todas --vies`
SEED_PICK = 20261130   # busca de `escolher`
SEED_RANDOM = 1        # montagem de 20 apostas aleatórias
SEED_SIM = 0           # sorteios justos; os com viés usam SEED_SIM + 1
SIM_CHUNK = 20_000     # sorteios por bloco: ~10 MB por bloco, qualquer que seja --sims


def bet_str(b) -> str:
    return " ".join(f"{int(x):02d}" for x in b)


def parse_bets(texts: list[str]) -> list[list[int]]:
    """Apostas de 6 dezenas, separadas por argumento ou por "/" (como "02 13 41 53 05 06/...")."""
    bets = []
    for t in texts:
        for part in t.split("/"):
            nums = [int(x) for x in re.split(r"[\s,;-]+", part.strip()) if x]
            if not nums:
                continue
            if len(nums) != 6 or len(set(nums)) != 6 or min(nums) < 1 or max(nums) > 60:
                raise ValueError(f"aposta inválida: {part.strip()!r} (são 6 dezenas distintas de 1 a 60)")
            bets.append(sorted(nums))
    if not bets:
        raise ValueError("nenhuma aposta informada")
    if len({tuple(b) for b in bets}) != len(bets):
        raise ValueError("há apostas repetidas")
    return bets


def no_three_consecutive(b) -> bool:
    return not any(b[i] + 2 == b[i + 1] + 1 == b[i + 2] for i in range(len(b) - 2))


def choose(w: np.ndarray, n: int = 20, seed: int = SEED_PICK, max_low: int | None = None,
           max_overlap: int = 2, candidates: int | None = None, k: int = 6) -> list[list[int]]:
    """Critérios 1–3 do docstring: busca aleatória (seed fixa) e escolha gulosa.

    Apostas de k dezenas: no máx. k // 3 dezenas até 31 (2 com 6, 3 com 9). Com k > 6, a
    sena com viés de cada candidata é a soma das C(k,6) combinações de 6 dentro dela, por
    isso há menos candidatas (2 mil). Com k = 6 o resultado é o mesmo de antes da opção k.
    """
    max_low = k // 3 if max_low is None else max_low
    candidates = (60_000 if k == 6 else 2_000) if candidates is None else candidates
    rng = np.random.default_rng(seed)
    cand = []
    while len(cand) < candidates:
        b = np.sort(rng.choice(60, k, replace=False) + 1)
        if (b <= 31).sum() <= max_low and no_three_consecutive(b):
            cand.append(b)
    cand = np.unique(np.array(cand), axis=0)
    if k == 6:
        ps = weighted.set_probabilities(w, cand - 1)
    else:
        sub = np.array(list(itertools.combinations(range(k), 6)))
        ps = weighted.set_probabilities(w, (cand[:, sub] - 1).reshape(-1, 6)).reshape(len(cand), -1).sum(axis=1)
    pick: list[list[int]] = []
    for i in np.argsort(-ps):
        b = set(cand[i].tolist())
        if all(len(b & set(p)) <= max_overlap for p in pick):
            pick.append(sorted(b))
            if len(pick) == n:
                break
    if len(pick) < n:
        raise ValueError(f"só {len(pick)} apostas cumprem os critérios; aumente os candidatos")
    return pick


def quadra_designs(quadras: list[list[int]], w: np.ndarray, n: int = 20) -> dict[str, list[list[int]]]:
    """Montagens de n apostas a partir das quadras (n / nº de quadras apostas por quadra)."""
    psena = lambda b: weighted.p_hits(b, w, 6)
    per = n // len(quadras)
    a1: list[list[int]] = []
    for q in quadras:  # complemento: os melhores pares entre as 8 dezenas mais pesadas fora da quadra
        top = sorted((d for d in range(1, 61) if d not in q), key=lambda d: -w[d - 1])[:8]
        cand = sorted((sorted(q + list(p)) for p in itertools.combinations(top, 2)), key=lambda b: -psena(b))
        a1 += [b for b in cand if b not in a1][:per]
    used = {d for q in quadras for d in q}
    rest = sorted((d for d in range(1, 61) if d not in used), key=lambda d: -w[d - 1])
    if len(rest) < 2 * n:
        raise ValueError("dezenas insuficientes para complementos distintos")
    a2 = [sorted(quadras[i % len(quadras)] + rest[2 * i:2 * i + 2]) for i in range(n)]
    rng = np.random.default_rng(SEED_RANDOM)
    b = [sorted(int(x) for x in rng.choice(60, 6, replace=False) + 1) for _ in range(n)]
    heavy = np.argsort(-w)[:12] + 1
    c = sorted((sorted(int(x) for x in s) for s in itertools.combinations(heavy, 6)), key=lambda s: -psena(s))[:n]
    return {"A1 quadras + complemento quente": a1, "A2 quadras + complementos distintos": a2,
            "B  apostas aleatórias": b, "C  as melhores no viés, sem quadras": c}


def union_rates(designs: dict[str, list[list[int]]], draws_fn, sims: int, seed: int) -> dict[str, tuple[float, float]]:
    """P(alguma aposta acerta 4+) e P(5+), por simulação; os mesmos sorteios para todos."""
    rng = np.random.default_rng(seed)
    mats = {k: np.array(v) for k, v in designs.items()}
    ge4 = dict.fromkeys(designs, 0)
    ge5 = dict.fromkeys(designs, 0)
    for s in range(0, sims, SIM_CHUNK):
        m = min(SIM_CHUNK, sims - s)
        d = draws_fn(m, rng)
        member = np.zeros((m, 61), bool)
        np.put_along_axis(member, d, True, axis=1)
        for k, bm in mats.items():
            h = member[:, bm].sum(axis=2, dtype=np.int8).max(axis=1)
            ge4[k] += int((h >= 4).sum())
            ge5[k] += int((h >= 5).sum())
    return {k: (ge4[k] / sims, ge5[k] / sims) for k in designs}


def evaluate(designs: dict[str, list[list[int]]], w: np.ndarray, sims: int) -> dict[str, dict]:
    log_w = np.log(w)
    fair = union_rates(designs, simulate_draws, sims, SEED_SIM)
    biased = union_rates(designs, lambda m, r: power.gumbel_weighted_draws(m, log_w, r), sims, SEED_SIM + 1)
    out = {}
    for k, bets in designs.items():
        arr = np.array(bets)
        out[k] = {
            "n": len(bets),
            "fair_sena": sum(comb(len(b), 6) for b in bets) / TOTAL,  # sem combinação de 6 em comum
            "bias_sena": sum(weighted.p_hits(b, w, 6) for b in bets),
            "fair_ge4": fair[k][0], "fair_ge5": fair[k][1], "bias_ge4": biased[k][0],
            "dezenas": int(np.unique(arr).size),
            "overlap": max((len(set(a) & set(b)) for a, b in itertools.combinations(bets, 2)), default=0),
            "low": float((arr <= 31).sum(axis=1).mean()),
        }
    return out


def one_in(p: float) -> str:
    return "—" if p <= 0 else "1 em " + br(1 / p)


def print_table(res: dict[str, dict], sims: int) -> None:
    print(f"{'':38s} {'JUSTO':^45s}  {'VIÉS HIPOTÉTICO':^33s}")
    print(f"{'Conjunto':38s} {'sena':>16s} {'quadra ou +':>13s} {'quina ou +':>14s}  "
          f"{'sena':>17s} {'quadra ou +':>13s}  {'dez.':>4s} {'sobr.':>5s} {'≤31':>4s}")
    for k, r in res.items():
        print(f"{k:38s} {one_in(r['fair_sena']):>16s} {one_in(r['fair_ge4']):>13s} {one_in(r['fair_ge5']):>14s}  "
              f"{one_in(r['bias_sena']):>17s} {one_in(r['bias_ge4']):>13s}  {r['dezenas']:>4d} {r['overlap']:>5d} "
              f"{br(r['low'], 1):>4s}")
    p = max(r["fair_ge4"] for r in res.values())
    print(f"\n   sena: exata. quadra/quina ou +: {br(sims)} sorteios simulados (seed {SEED_SIM}; com viés,")
    print(f"   {SEED_SIM + 1}); erro relativo de ~{br(100 / np.sqrt(sims * p), 1)}% na quadra e ~10× maior na quina.")
    print("   dez.: dezenas diferentes usadas; sobr.: maior nº de dezenas em comum entre duas")
    print("   apostas; ≤31: média de dezenas até 31 por aposta.")


def print_bets(title: str, bets: list[list[int]]) -> None:
    print(f"\n{title}:")
    for i in range(0, len(bets), 5):
        print("   " + "    ".join(bet_str(b) for b in bets[i:i + 5]))


def write_bets(path: str, bets: list[list[int]], title: str) -> None:
    """Uma aposta por linha; as linhas com # são comentário."""
    lines = [f"# {title}",
             "# Num sorteio justo toda aposta tem a mesma chance; os critérios só evitam combinações",
             "# populares (prêmio dividido) e repetição entre as apostas. Gerado por megasena.apostas.",
             *(bet_str(b) for b in bets)]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


FOOTER = ("Num sorteio justo, quaisquer apostas distintas têm a mesma chance de sena. Os critérios\n"
          "mudam a chance de prêmios menores e o risco de dividir o prêmio, não a sena. O cenário com\n"
          f"viés é hipotético (H1 não confirmada; teste nos concursos 3092–3541).")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m megasena.apostas", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sims", type=int, default=2_000_000, help="sorteios simulados (padrão 2 milhões)")
    periodo.add_argument(ap)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("escolher", help="apostas pelos critérios da pesquisa")
    e.add_argument("--n", type=int, default=20)
    e.add_argument("--seed", type=int, default=SEED_PICK)
    e.add_argument("--dezenas", type=int, default=6, help="dezenas por aposta, de 6 a 15 (padrão 6)")
    e.add_argument("--saida", help="grava as apostas escolhidas neste arquivo, uma por linha")
    q = sub.add_parser("quadras", help="montagens a partir das quadras que mais saíram")
    q.add_argument("--n", type=int, default=20)
    v = sub.add_parser("avaliar", help="avalia as suas apostas")
    v.add_argument("apostas", nargs="+", help='cada uma entre aspas, ou separadas por "/"')
    a = ap.parse_args(argv)
    periodo.apply(a)
    if a.sims < SIM_CHUNK:
        ap.error(f"--sims precisa ser pelo menos {SIM_CHUNK}")

    w = np.exp(bias_weights(SEED_BIAS))
    if a.cmd == "avaliar":
        try:
            designs = {"Suas apostas": parse_bets(a.apostas)}
        except ValueError as err:
            ap.error(str(err))
        title = f"AVALIAÇÃO DE {len(designs['Suas apostas'])} APOSTAS"
    elif a.cmd == "escolher":
        if a.n < 1:
            ap.error("--n precisa ser pelo menos 1")
        if not 6 <= a.dezenas <= 15:
            ap.error("--dezenas vai de 6 a 15")
        pick = choose(w, a.n, a.seed, k=a.dezenas)
        rng = np.random.default_rng(SEED_RANDOM)
        rand = [sorted(int(x) for x in rng.choice(60, a.dezenas, replace=False) + 1) for _ in range(a.n)]
        designs = {"Escolhidas (critérios da pesquisa)": pick, "Aleatórias (comparação)": rand}
        title = (f"{a.n} APOSTAS DE {a.dezenas} DEZENAS PELOS CRITÉRIOS DA PESQUISA (seed {a.seed}; "
                 f"custo de {br(a.n * comb(a.dezenas, 6))} apostas simples)")
    else:
        df = io.load_clean()
        top = repetidas.top_groups(periodo.filtrar(df).reset_index(drop=True), 4, 0)
        quadras = [t["dezenas"] for t in top]
        if a.n % len(quadras):
            ap.error(f"--n precisa ser múltiplo de {len(quadras)} (nº de quadras empatadas)")
        print(f"Quadras que mais saíram ({top[0]['vezes']} vezes cada): "
              + " / ".join(bet_str(x) for x in quadras) + "\n")
        designs = quadra_designs(quadras, w, a.n)
        title = f"{a.n} APOSTAS A PARTIR DAS QUADRAS"

    res = evaluate(designs, w, a.sims)
    print(title)
    print_table(res, a.sims)
    if a.cmd == "escolher":
        print_bets("Apostas escolhidas", designs["Escolhidas (critérios da pesquisa)"])
        print(f"\n   Critérios: no máx. 2 dezenas em comum entre duas apostas; no máx. {a.dezenas // 3} dezenas até 31 e")
        print("   nada de 3 consecutivas (menos populares); entre essas, as de maior chance no cenário com viés.")
        if a.saida:
            write_bets(a.saida, designs["Escolhidas (critérios da pesquisa)"], title)
            print(f"\n   Gravadas em {a.saida}.")
    elif a.cmd == "quadras":
        for k in list(designs)[:2]:
            print_bets(k.split(" ", 1)[1].strip().capitalize(), designs[k])
    print("\n" + FOOTER + f" {periodo.rotulo().capitalize()}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
