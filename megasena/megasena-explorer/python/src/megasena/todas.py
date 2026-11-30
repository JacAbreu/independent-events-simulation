"""Todas as 50.063.860 combinações conferidas contra o histórico (concursos 1–3091).

Uso:
    python -m megasena.todas                      # resumo de todas as combinações
    python -m megasena.todas 3 14 15 32 47 59     # e onde a sua combinação fica entre elas
    python -m megasena.todas --top 30             # lista mais combinações campeãs
    python -m megasena.todas --refazer            # ignora o cache e recalcula
    python -m megasena.todas 3 14 15 32 47 59 --vies   # e no cenário HIPOTÉTICO com viés

O motor Go (`go/bin/megaenum`) calcula, para cada combinação de 6 dezenas, em
quantos sorteios ela teria feito terno, quadra, quina e sena, e já devolve os
resumos (distribuições e campeãs). A tabela completa fica em cache **no disco**, em
`data/cache/` (4 bytes por combinação, ~200 MB, ordem lexicográfica), e nunca é
carregada inteira na memória: o Go grava em blocos de ~1,7 MB, e consultar uma
combinação é ler 4 bytes na posição dela. O nome do arquivo leva o hash dos
sorteios e da versão do formato; se o histórico mudar, o cache é refeito.

Com --vies: supõe o mesmo viés hipotético de `prob --vies` (pesos Plackett-Luce que
reproduzem as médias a posteriori de 1546–3091, hipótese H1 não confirmada) e calcula
a chance EXATA de sena de cada uma das 50 milhões de combinações (`megaenum -vies`,
~6 s, poucos MB de RAM). O resumo fica em cache no disco, com a chave nos pesos.

Comparação com o acaso: num sorteio justo, os sorteios são independentes, então
para qualquer combinação (q6, q5, q4) segue uma multinomial com as probabilidades
exatas de sena, quina e quadra. O número esperado de combinações em cada célula é
50.063.860 × essa probabilidade: exato, sem simulação.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from math import comb
from pathlib import Path

import numpy as np

from . import io, megasim, periodo, theory

LAST_SEEN = 3091
TOTAL = comb(60, 6)
REC = 4  # bytes por combinação: q3, q4, q5, q6
FORMAT = "megaenum/2"
BINARY = megasim.GO_DIR / "bin" / "megaenum"
CACHE = io.ROOT / "data" / "cache"
_BINOM = [[comb(n, k) for k in range(7)] for n in range(61)]


def build(force: bool = False) -> None:
    if BINARY.exists() and not force:
        return
    subprocess.run(["go", "build", "-o", str(BINARY), "./cmd/megaenum"], cwd=megasim.GO_DIR, check=True)


def rank(bet) -> int:
    """Posição lexicográfica da combinação (a mesma do Go): 01 02 03 04 05 06 é a 0."""
    x = sorted(int(v) - 1 for v in bet)
    return TOTAL - 1 - sum(_BINOM[59 - x[5 - i]][i + 1] for i in range(6))


def unrank(r: int) -> list[int]:
    c = TOTAL - 1 - r
    out = [0] * 6
    for i in range(6, 0, -1):
        v = i - 1
        while _BINOM[v + 1][i] <= c:
            v += 1
        c -= _BINOM[v][i]
        out[6 - i] = 60 - v
    return out


def draws_key(d: np.ndarray) -> str:
    return hashlib.sha256(FORMAT.encode() + np.ascontiguousarray(d, dtype=np.int8).tobytes()).hexdigest()[:16]


def compute(d: np.ndarray, force: bool = False, top: int = 30) -> tuple[Path, dict]:
    """(caminho da tabela no disco, resumo). Usa o cache se já existir."""
    CACHE.mkdir(parents=True, exist_ok=True)
    key = draws_key(d)
    bin_path, meta_path = CACHE / f"todas_{key}.bin", CACHE / f"todas_{key}.json"
    fresh = force or not (bin_path.exists() and meta_path.exists())
    if not fresh and json.loads(meta_path.read_text()).get("top", 0) < top:
        fresh = True  # o resumo guardado tem menos campeãs do que o pedido
    if fresh:
        build()
        payload = json.dumps({"draws": d.astype(int).tolist(), "top": top})
        proc = subprocess.run([str(BINARY), str(bin_path)], input=payload, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"megaenum falhou: {proc.stderr.strip()}")
        meta = json.loads(proc.stdout)
        meta["key"], meta["top"] = key, top
        meta_path.write_text(json.dumps(meta))
    meta = json.loads(meta_path.read_text())
    if bin_path.stat().st_size != TOTAL * REC:
        raise RuntimeError(f"{bin_path} tem tamanho errado; rode com --refazer")
    meta["from_cache"] = not fresh
    return bin_path, meta


def prune(keep: set[str]) -> list[Path]:
    """Apaga as tabelas em cache (~200 MB cada) cujas chaves não estão em `keep`.

    No modo --tudo, cada concurso novo gera uma tabela; ficam só a de 1–3091 e a atual.
    """
    removed = []
    for f in sorted(CACHE.glob("todas_*")):
        if f.stem.removeprefix("todas_") not in keep:
            f.unlink()
            removed.append(f)
    return removed


def lookup(path: Path, bet) -> dict:
    """Lê só os 4 bytes da combinação no arquivo."""
    with open(path, "rb") as f:
        f.seek(rank(bet) * REC)
        q3, q4, q5, q6 = f.read(REC)
    return {"terno": q3, "quadra": q4, "quina": q5, "sena": q6}


def margins(meta: dict) -> dict[str, np.ndarray]:
    """Distribuição de cada faixa sobre as 50 milhões de combinações (do resumo do Go)."""
    joint = np.array(meta["joint"], dtype=np.int64)
    terno = np.array(meta["terno"], dtype=np.int64)
    return {"sena": joint.sum(axis=(1, 2)), "quina": joint.sum(axis=(0, 2)),
            "quadra": joint.sum(axis=(0, 1)), "terno": terno[:int(np.flatnonzero(terno).max()) + 1]}


def expected_joint(n: int) -> np.ndarray:
    """Nº esperado de combinações com (q6, q5, q4) num histórico justo de n sorteios (2×8×32)."""
    from scipy.special import gammaln
    p6, p5, p4 = (float(theory.p_hits(6, j)) for j in (6, 5, 4))
    lp = np.log([p6, p5, p4, 1 - p6 - p5 - p4])
    a, b, c = np.meshgrid(np.arange(2), np.arange(8), np.arange(32), indexing="ij")
    rest = n - a - b - c
    logp = (gammaln(n + 1) - gammaln(a + 1) - gammaln(b + 1) - gammaln(c + 1) - gammaln(rest + 1)
            + a * lp[0] + b * lp[1] + c * lp[2] + rest * lp[3])
    return TOTAL * np.exp(logp)


def expected_terno(n: int, kmax: int) -> np.ndarray:
    from scipy.stats import binom
    return TOTAL * binom.pmf(np.arange(kmax + 1), n, float(theory.p_hits(6, 3)))


def compute_bias(lw: np.ndarray, force: bool = False, top: int = 30) -> dict:
    """Resumo do fator (P com viés ÷ P justo) das 50 milhões de combinações; com cache."""
    CACHE.mkdir(parents=True, exist_ok=True)
    w = np.exp(lw - lw.max())
    key = hashlib.sha256(b"megaenum-vies/1" + np.asarray(w, dtype="<f8").tobytes()
                         + str(top).encode()).hexdigest()[:16]
    path = CACHE / f"vies_{key}.json"
    fresh = force or not path.exists()
    if fresh:
        build()
        proc = subprocess.run([str(BINARY), "-vies"], input=json.dumps({"weights": w.tolist(), "top": top}),
                              capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"megaenum -vies falhou: {proc.stderr.strip()}")
        path.write_text(proc.stdout)
    out = json.loads(path.read_text())
    if abs(out["sum_p"] - 1) > 1e-9:
        raise RuntimeError(f"as probabilidades somam {out['sum_p']}, não 1: cache corrompido? use --refazer")
    out["from_cache"], out["path"], out["weights"] = not fresh, path, w
    return out


def factor_quantiles(hist: np.ndarray, bin_width: float, qs) -> list[float]:
    """Quantis do fator a partir do histograma (precisão de meia faixa)."""
    cum = np.cumsum(hist) / hist.sum()
    return [(int(np.searchsorted(cum, q)) + 0.5) * bin_width for q in qs]


def print_bias(bias: dict, bet, seed: int) -> dict:
    from . import weighted
    hist = np.array(bias["hist"], dtype=np.int64)
    bw = bias["bin"]
    p0 = 1 / TOTAL
    how = "lido do cache" if bias["from_cache"] else f"calculado agora em {br(bias['elapsed_seconds'], 1)} s"
    print("\nCENÁRIO HIPOTÉTICO COM VIÉS: e se o leve desvio visto em 2013–2026 fosse real?")
    print("   (Hipótese H1, NÃO confirmada; o teste usa os concursos 3092–3541. Partindo de 50%, o")
    print("   modelo M4 (justo × viciado) dá 35% de chance de a máquina ser justa: megasena.preditiva.)")
    print(f"   Chance exata de sena de cada uma das {br(TOTAL)} combinações ({how}).")
    print(f"   Conferência: as chances somam {br(bias['sum_p'], 12)} (tem de dar 1).")
    q = factor_quantiles(hist, bw, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    print("\n   Fator = chance com viés ÷ chance no sorteio justo (1 = não muda nada)")
    print(f"   Menor {br(bias['min'][0]['factor'], 3)}  ·  1% {br(q[0], 2)}  ·  5% {br(q[1], 2)}  ·  "
          f"25% {br(q[2], 2)}  ·  mediana {br(q[3], 2)}  ·  75% {br(q[4], 2)}  ·  95% {br(q[5], 2)}  ·  "
          f"99% {br(q[6], 2)}  ·  maior {br(bias['max'][0]['factor'], 3)}")
    print(f"   Média: exatamente 1 (o viés só redistribui a chance). Acima de 1: "
          f"{br(bias['above_1'])} combinações ({pct(bias['above_1'] / TOTAL)}).")
    for title, rows in (("MAIS FAVORECIDAS", bias["max"][:10]), ("MENOS FAVORECIDAS", bias["min"][:10])):
        print(f"\n   {title} pelo viés hipotético")
        for r in rows:
            print(f"   {' '.join(f'{x:02d}' for x in r['numbers'])}   fator {br(r['factor'], 3)}   "
                  f"sena 1 em {br(1 / (p0 * r['factor']))}")
    print(f"   (A mais favorecida é a das 6 dezenas mais pesadas. Os pesos vêm de uma calibração por")
    print(f"   simulação, seed {seed}; com outra seed o fator máximo muda um pouco, ex. 1,74 na etapa 4.)")
    if bet is not None:
        fac = float(weighted.set_probabilities(bias["weights"], np.array([[b - 1 for b in bet]]))[0]) * TOTAL
        i = min(int(fac / bw), len(hist) - 1)
        above, same_bin = int(hist[i + 1:].sum()), int(hist[i])
        print(f"\n   SUA COMBINAÇÃO {' '.join(f'{x:02d}' for x in bet)}: fator {br(fac, 3)} → sena 1 em "
              f"{br(1 / (p0 * fac))} em vez de 1 em {br(TOTAL)}")
        print(f"   Entre {pct(above / TOTAL)} e {pct((above + same_bin) / TOTAL)} das combinações "
              f"seriam mais favorecidas que ela.")
    print("\n   Mesmo a mais favorecida continua com chance desprezível, e este ranking não é")
    print("   estratégia de aposta: o viés pode não existir e não considera a divisão do prêmio.")
    out = {"factor_max": bias["max"][0]["factor"], "factor_min": bias["min"][0]["factor"]}
    if bet is not None:
        out.update(factor=fac, more_favored=(above / TOTAL, (above + same_bin) / TOTAL))
    return out


def br(x: float, nd: int = 0) -> str:
    t = f"{x:,.{nd}f}"
    return t.replace(",", "X").replace(".", ",").replace("X", ".")


def pct(x: float) -> str:
    return f"{br(100 * x, 2)}%" if x >= 1e-4 else f"{br(100 * x, 5)}%"


def main(argv=None, resumo: dict | None = None) -> int:
    """`resumo`, se dado, recebe os números principais (usado por megasena.geral)."""
    ap = argparse.ArgumentParser(prog="python -m megasena.todas", description=__doc__.split("\n\n")[0])
    ap.add_argument("dezenas", type=int, nargs="*")
    ap.add_argument("--top", type=int, default=10, help="quantas combinações campeãs listar por faixa")
    ap.add_argument("--refazer", action="store_true", help="ignora o cache e recalcula")
    ap.add_argument("--vies", action="store_true",
                    help="inclui o cenário HIPOTÉTICO com viés (o mesmo de megasena.prob --vies)")
    ap.add_argument("--seed", type=int, default=20261127,
                    help="seed da calibração dos pesos do viés (a mesma padrão de megasena.prob)")
    periodo.add_argument(ap)
    a = ap.parse_args(argv)
    periodo.apply(a)

    df = io.load_clean()
    d = io.draws(periodo.filtrar(df))
    n = len(d)
    t0 = time.perf_counter()
    path, meta = compute(d, force=a.refazer, top=max(a.top, 30))
    prune({meta["key"], draws_key(io.draws(df[df["Concurso"] <= periodo.H1_SEEN]))})
    t_load = time.perf_counter() - t0
    exp = expected_joint(n)
    obs = margins(meta)
    kmax = len(obs["terno"]) - 1
    emarg = {"sena": exp.sum(axis=(1, 2)), "quina": exp.sum(axis=(0, 2)),
             "quadra": exp.sum(axis=(0, 1)), "terno": expected_terno(n, kmax)}

    print(f"TODAS AS {br(TOTAL)} COMBINAÇÕES CONFERIDAS CONTRA {br(n)} SORTEIOS ({periodo.rotulo()})")
    how = f"lido do cache em {br(t_load, 2)} s" if meta["from_cache"] else "calculado agora"
    print(f"   Cálculo no motor Go: {br(meta['elapsed_seconds'], 1)} s; nesta execução: {how}")
    print(f"   Tabela no disco: {path.relative_to(io.ROOT)} ({br(TOTAL * REC / 1e6)} MB)")
    print("   No sorteio justo, todas têm a mesma chance: 1 em 50.063.860 de sena por concurso.")
    print("   O que muda de uma para outra é só o passado: quantas vezes teria premiado.")

    print("\nQUANTAS VEZES CADA COMBINAÇÃO TERIA PREMIADO NO HISTÓRICO")
    print(f"   {'Faixa':<8s} {'Vezes':>5s}   {'Combinações':>13s}   {'Esperado ao acaso':>17s}")
    for name in ("sena", "quina", "quadra", "terno"):
        o, e = obs[name], emarg[name]
        top = int(np.flatnonzero(o).max())
        first = int(np.flatnonzero(o).min()) if name == "terno" else 0
        for k in range(first, top + 1):
            if name == "terno" and k % 2 and k not in (first, top):  # terno: só as linhas pares
                continue
            label = name if k == first else ""
            print(f"   {label:<8s} {k:>5d}   {br(o[k]):>13s}   {br(e[k], 1 if e[k] < 100 else 0):>17s}")
    joint = np.array(meta["joint"], dtype=np.int64)
    never = int(joint[0, 0, 0])
    print(f"\n   Nunca teriam feito nem quadra: {br(never)} ({pct(never / TOTAL)}; "
          f"ao acaso, {br(exp[0, 0, 0])}).")
    print("   As linhas não são testes independentes (as combinações se sobrepõem); servem para ver")
    print("   que o histórico real tem a forma que o acaso daria. Exploratório.")

    for name, plural, col in (("quina", "quinas", 8), ("quadra", "quadras", 7)):
        ch = meta["champions"][name]
        rows = ch["rows"]
        n_max = sum(r[col] == ch["max"] for r in rows)
        k = min(len(rows), max(a.top, n_max))
        while k < len(rows) and rows[k][col] == rows[k - 1][col]:
            k += 1  # não corta um empate
        print(f"\nCOMBINAÇÕES COM MAIS {plural.upper()} NO HISTÓRICO (máximo: {ch['max']} vezes, "
              f"{n_max} {'combinação' if n_max == 1 else 'combinações'})")
        print(f"   {'Combinação':<19s}  sena  quina  quadra  terno")
        for r in rows[:k]:
            print(f"   {' '.join(f'{x:02d}' for x in r[:6]):<19s}  {r[9]:>4d}  {r[8]:>5d}  {r[7]:>6d}  {r[6]:>5d}")

    bet = None
    if a.dezenas:
        from .prob import parse_bet
        try:
            bet = parse_bet(a.dezenas).tolist()
        except ValueError as e:
            ap.error(str(e))
        if len(bet) != 6:
            ap.error("a tabela tem combinações de 6 dezenas; para apostas maiores use megasena.prob")
    if bet is not None:
        t0 = time.perf_counter()
        hit = lookup(path, bet)
        t_q = time.perf_counter() - t0
        print(f"\nSUA COMBINAÇÃO: {' '.join(f'{x:02d}' for x in bet)} (posição {br(rank(bet))} da tabela; "
              f"consulta em {br(1e6 * t_q)} µs)")
        print(f"   Teria feito: sena {hit['sena']}, quina {hit['quina']}, quadra {hit['quadra']}, "
              f"terno {hit['terno']} vezes.")
        quadra = obs["quadra"]  # distribuição já calculada pelo Go: nada a varrer
        better, same = int(quadra[hit["quadra"] + 1:].sum()), int(quadra[hit["quadra"]])
        print(f"   Em quadras, {br(better)} combinações ({pct(better / TOTAL)}) tiveram mais e "
              f"{br(same)} ({pct(same / TOTAL)}) o mesmo número.")
        print("   Isso descreve o passado. Num sorteio justo, a chance no próximo é a mesma de qualquer outra.")
        if resumo is not None:
            resumo.update(hit=hit, more_quadras=better / TOTAL,
                          quadra_max=meta["champions"]["quadra"]["max"])
    if a.vies:
        from .prob import bias_weights
        info = print_bias(compute_bias(bias_weights(a.seed), force=a.refazer), bet, a.seed)
        if resumo is not None:
            resumo.update(info)
    return 0


if __name__ == "__main__":
    sys.exit(main())
