"""Ordem de extração das dezenas, da API pública do portal de loterias da Caixa.

Uso:
    python -m megasena.ordem baixar      # grava data/raw/ordem_sorteio.jsonl (retomável)
    python -m megasena.ordem conferir    # confere contra a planilha oficial
    python -m megasena.ordem analisar    # teste H5 (reports/hipoteses.md)

A planilha traz as dezenas em ordem crescente. A API do portal
(servicebus2.caixa.gov.br/portaldeloterias/api/megasena/<n>) traz também
`dezenasSorteadasOrdemSorteio`. Guardamos a resposta bruta de cada concurso, uma
linha JSON por concurso, sem editar nada. O mesmo arquivo completa a planilha com
os concursos novos (``megasena.atualizar``). As análises usam só até o concurso
3091: os seguintes ficam reservados ao teste prospectivo de H1.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request

import numpy as np

from . import io, periodo

LAST_SEEN = 3091
URL = "https://servicebus2.caixa.gov.br/portaldeloterias/api/megasena/{}"
RAW = io.API_JSONL
PAUSE = 0.3  # segundos entre requisições, para não sobrecarregar o servidor
HEADERS = {"User-Agent": "megasena-explorer (estudo estatistico)", "Accept": "application/json"}


def fetch(n: int | str = "") -> dict:
    """Resposta da API para o concurso n (sem n: o último concurso realizado)."""
    req = urllib.request.Request(URL.format(n), headers=HEADERS)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def latest() -> int:
    """Número do último concurso realizado, segundo a API."""
    return int(fetch()["numero"])


def _done() -> set[int]:
    if not RAW.exists():
        return set()
    return {json.loads(line)["numero"] for line in RAW.read_text().splitlines() if line.strip()}


def download(last: int = LAST_SEEN) -> int:
    """Baixa os concursos que faltam; devolve quantos baixou."""
    have = _done()
    todo = [n for n in range(1, last + 1) if n not in have]
    with RAW.open("a") as f:
        for i, n in enumerate(todo):
            for attempt in range(5):
                try:
                    data = fetch(n)
                    break
                except Exception as e:  # rede instável: espera e tenta de novo
                    if attempt == 4:
                        raise RuntimeError(f"concurso {n}: {e}") from e
                    time.sleep(5 * (attempt + 1))
            if data.get("numero") != n:
                raise RuntimeError(f"concurso {n}: a API devolveu {data.get('numero')}")
            f.write(json.dumps(data, ensure_ascii=False) + "\n")
            f.flush()
            if i % 200 == 0:
                print(f"  {n}/{last}", flush=True)
            time.sleep(PAUSE)
    return len(todo)


def load_order() -> np.ndarray:
    """Matriz N×6 com as dezenas na ordem de extração, concursos 1..periodo.ultimo() em ordem."""
    rows = {}
    for line in RAW.read_text().splitlines():
        if line.strip():
            j = json.loads(line)
            if j["numero"] <= periodo.ultimo():
                rows[j["numero"]] = [int(x) for x in j["dezenasSorteadasOrdemSorteio"]]
    return np.array([rows[n] for n in sorted(rows)])


def check() -> list[str]:
    """Confere a ordem baixada contra a planilha oficial. Devolve as divergências."""
    df = io.load_clean()
    d = io.draws(periodo.filtrar(df))
    order = load_order()
    problems = []
    if len(order) != len(d):
        problems.append(f"{len(order)} concursos baixados, a planilha tem {len(d)}")
        return problems
    for i, (o, s) in enumerate(zip(order, d)):
        if sorted(o.tolist()) != s.tolist():
            problems.append(f"concurso {i + 1}: ordem {o.tolist()} ≠ planilha {s.tolist()}")
    return problems


# ---------------------------------------------------------------- H5

POS_VAR = 35 / 12  # variância da posição uniforme em 1..6
H5_SEED = 20261131
GLOBE_CHANGE = 1140  # globo único desde este concurso (fonte secundária, a confirmar)


def position_stats(order: np.ndarray) -> dict:
    """Frequência, posição média (1..6) e tabela dezena × posição."""
    pos = np.broadcast_to(np.arange(1, 7), order.shape)
    b = order.ravel() - 1
    n = np.bincount(b, minlength=60)
    mean = np.bincount(b, weights=pos.ravel(), minlength=60) / np.maximum(n, 1)
    # contagem dezena × posição por bincount (np.add.at dava o mesmo, ~10× mais lento)
    table = np.bincount(b * 6 + pos.ravel() - 1, minlength=360).reshape(60, 6).astype(float)
    return {"n": n, "mean": mean, "table": table}


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Correlação de Spearman (postos médios nos empates), sem o custo fixo do scipy.

    Igual a scipy.stats.spearmanr até ~1e-16 (conferido em test_ordem).
    """
    from scipy.stats import rankdata
    rx, ry = rankdata(x), rankdata(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    return float((rx @ ry) / np.sqrt((rx @ rx) * (ry @ ry)))


def h5_statistics(order: np.ndarray) -> dict:
    st = position_stats(order)
    n, m, t = st["n"], st["mean"], st["table"]
    e = n[:, None] / 6
    return {
        "spearman": spearman(n, m),
        "global": float((n * (m - 3.5) ** 2).sum() / POS_VAR),
        "chi2_table": float(((t - e) ** 2 / np.where(e > 0, e, 1)).sum()),
        "mean": m,
    }


def h5_test(order: np.ndarray, reps: int = 10_000, seed: int = H5_SEED) -> dict:
    """Testes de H5 por permutação: as ordens são embaralhadas dentro de cada sorteio.

    As frequências não mudam com a permutação; só a posição de cada dezena.
    """
    from .randomness import benjamini_hochberg
    obs = h5_statistics(order)
    rng = np.random.default_rng(seed)
    sp, gl, ch = np.empty(reps), np.empty(reps), np.empty(reps)
    dev = np.empty((reps, 60))
    for r in range(reps):
        x = h5_statistics(rng.permuted(order, axis=1))
        sp[r], gl[r], ch[r] = x["spearman"], x["global"], x["chi2_table"]
        dev[r] = np.abs(x["mean"] - 3.5)
    pv = lambda null, o: float((np.sum(null >= o - 1e-12) + 1) / (reps + 1))
    p_ball = (np.sum(dev >= np.abs(obs["mean"] - 3.5)[None, :] - 1e-12, axis=0) + 1) / (reps + 1)
    return {
        "obs": obs,
        "p_spearman": float((np.sum(sp <= obs["spearman"] + 1e-12) + 1) / (reps + 1)),  # unilateral: negativo
        "null_spearman": (float(sp.mean()), np.percentile(sp, [2.5, 97.5])),
        "p_global": pv(gl, obs["global"]),
        "p_table": pv(ch, obs["chi2_table"]),
        "p_ball": p_ball,
        "q_ball": benjamini_hochberg(p_ball),
        "reps": reps,
    }


def br(x: float, nd: int = 0) -> str:
    t = f"{x:,.{nd}f}"
    return t.replace(",", "X").replace(".", ",").replace("X", ".")


def report_h5(order: np.ndarray, reps: int = 10_000) -> dict:
    n_draws = len(order)
    res = h5_test(order, reps)
    o = res["obs"]
    print(f"\nH5: A ORDEM DE EXTRAÇÃO DEPENDE DA DEZENA? ({br(n_draws)} sorteios, "
          f"{br(reps)} permutações, seed {H5_SEED})")
    lo, hi = res["null_spearman"][1]
    print(f"   Teste principal: frequência × posição média, Spearman {br(o['spearman'], 3)} "
          f"(ao acaso, 95% entre {br(lo, 3)} e {br(hi, 3)}); p unilateral = {br(res['p_spearman'], 3)}"
          f"  → {'REJEITA o nulo' if res['p_spearman'] < 0.05 else 'não rejeita'}")
    print(f"   Global (posições médias longe de 3,5): p = {br(res['p_global'], 3)}")
    print(f"   Tabela dezena × posição (qui²): p = {br(res['p_table'], 3)}")
    q = res["q_ball"]
    flagged = [i + 1 for i in np.argsort(q) if q[i] < 0.05]
    i = int(np.argmin(res["p_ball"]))
    print(f"   Por dezena (BH): {'nenhuma' if not flagged else ', '.join(f'{b:02d}' for b in flagged)}; "
          f"a mais extrema é a {i + 1:02d} (posição média {br(o['mean'][i], 2)}, p = {br(res['p_ball'][i], 4)}, "
          f"q = {br(q[i], 2)})")
    for name in ("10", "26"):
        b = int(name) - 1
        print(f"   Dezena {name}: posição média {br(o['mean'][b], 2)} (p = {br(res['p_ball'][b], 3)})")
    return res


def analyze(resumo: dict | None = None) -> int:
    """`analisar`: confere a ordem baixada e roda H5 (principal + exploratório)."""
    if not RAW.exists():
        print("Arquivo da ordem de extração não encontrado: rode `python -m megasena.ordem baixar`.")
        return 1
    probs = check()
    if probs:
        print(f"A ordem baixada NÃO confere com a planilha ({len(probs)} divergências); H5 não roda.")
        for p in probs[:20]:
            print("  " + p)
        return 1
    order = load_order()
    print(f"Ordem conferida: {len(order)} concursos, cada um uma permutação das dezenas da planilha.")
    res = report_h5(order)
    if resumo is not None:
        resumo["h5"] = res
    print("\nEXPLORATÓRIO (declarado no registro): antes e depois da troca de equipamento")
    report_h5(order[:GLOBE_CHANGE - 1], reps=2_000)
    report_h5(order[GLOBE_CHANGE - 1:], reps=2_000)
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--tudo" in argv:
        argv.remove("--tudo")
        periodo.usar_tudo()
    if periodo.aviso():
        print(periodo.aviso() + "\n")
    cmd = argv[0] if argv else "conferir"
    if cmd == "analisar":
        return analyze()
    if cmd == "baixar":
        print(f"baixados: {download()}")
    probs = check()
    print("confere com a planilha: " + ("sim" if not probs else f"NÃO ({len(probs)} divergências)"))
    for p in probs[:20]:
        print("  " + p)
    return 0 if not probs else 1


if __name__ == "__main__":
    sys.exit(main())
