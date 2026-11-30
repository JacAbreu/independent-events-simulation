"""Etapa 4: validação do motor Go, benchmark Go × NumPy, cenário com viés e
estratégias simuladas. Gera `reports/etapa4.md` e `reports/benchmark.md`.

Uso: ``python -m megasena.etapa4`` (≈ 2 min; compila o Go se preciso).
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import time
from itertools import combinations

import numpy as np
from scipy import stats

from . import bayes, io, megasim, power, theory, weighted
from .report_etapa3 import fmt as br_num
from .simulation import simulate_draws

REPORTS = io.ROOT / "reports"
RESULTS_JSON = REPORTS / "etapa4_resultados.json"
LAST_SEEN = 3091
SEED = 4004


def bias_model():
    df = io.load_clean()
    d = io.draws(df[(df["Concurso"] > 1545) & (df["Concurso"] <= LAST_SEEN)])
    target = bayes.fit(d).posterior_mean()
    lw = power.calibrate_weights(target, seed=SEED)
    return target, np.exp(lw - lw.max())


def validate_go(n: int) -> list[dict]:
    bets = [list(range(1, k + 1)) for k in range(6, 11)]
    h = megasim.hits_fixed(bets, n, seed=SEED)
    rows = []
    for b, k in enumerate(range(6, 11)):
        for j in (4, 5, 6):
            p = float(theory.p_hits(k, j))
            e = n * p
            z = (h[b, j] - e) / np.sqrt(e * (1 - p))
            rows.append({"k": k, "h": j, "obs": int(h[b, j]), "esperado": e, "z": float(z)})
    return rows


def benchmark() -> dict:
    bet = np.array([3, 14, 15, 27, 32, 58])
    # NumPy (um núcleo efetivo)
    n_np = 4_000_000
    rng = np.random.default_rng(SEED)
    t0 = time.perf_counter()
    for s in range(0, n_np, 100_000):
        d = simulate_draws(100_000, rng)
        np.bincount(np.isin(d, bet).sum(axis=1), minlength=7)
    t_np = time.perf_counter() - t0
    out = {"numpy": {"draws": n_np, "seconds": t_np, "per_s": n_np / t_np}}
    megasim.build()
    for w in (1, os.cpu_count() or 1):
        n = 400_000_000
        r = megasim.run({"seed": SEED, "draws": n, "workers": w,
                         "strategy": {"type": "fixed", "bets": [bet.tolist()]}})
        out[f"go_{w}"] = {"draws": n, "seconds": r["elapsed_seconds"],
                          "per_s": n / r["elapsed_seconds"], "workers": w}
    go_ver = subprocess.run(["go", "version"], capture_output=True, text=True).stdout.strip()
    out["machine"] = {"cpus": os.cpu_count(), "platform": platform.platform(),
                      "processor": platform.processor() or "a verificar",
                      "python": platform.python_version(), "numpy": np.__version__, "go": go_ver}
    return out


def bias_scenario(target, w) -> dict:
    order = np.argsort(-target)
    top6 = sorted((order[:6] + 1).tolist())
    bottom6 = sorted((order[-6:] + 1).tolist())
    res = {"p_min_max": [float(target.min()), float(target.max())],
           "top6": top6, "bottom6": bottom6, "apostas": {}}
    for name, bet in (("mais favorecidas", top6), ("menos favorecidas", bottom6)):
        res["apostas"][name] = {NAMES[j]: weighted.p_hits(bet, w, j) / float(theory.p_hits(6, j))
                                for j in (4, 5, 6)}
    # distribuição do fator da sena entre apostas simples aleatórias (exato)
    rng = np.random.default_rng(SEED)
    bets = np.sort(np.argpartition(rng.random((20_000, 60)), 6, axis=1)[:, :6], axis=1)
    f = weighted.set_probabilities(w, bets) * theory.TOTAL_COMBINATIONS
    res["sena_aleatorias"] = {"n": len(f), "media": float(f.mean()),
                              "p5_p50_p95": np.percentile(f, [5, 50, 95]).tolist(),
                              "max": float(f.max()), "min": float(f.min())}
    # máximo possível: a melhor combinação é a das 6 mais pesadas
    res["sena_max_possivel"] = res["apostas"]["mais favorecidas"]["sena"]
    return res


NAMES = {4: "quadra", 5: "quina", 6: "sena"}


def strategies(w) -> dict:
    """Carreiras de 3.091 concursos (aquecimento 500), 2.000 rodadas por cenário."""
    out = {}
    for model_name, model in (("uniforme", {"type": "uniform"}),
                              ("com viés", {"type": "weighted", "weights": w.tolist()})):
        for strat in ("random", "hot", "cold"):
            cfg = {"seed": SEED, "draws": 3091, "runs": 2000, "model": model,
                   "strategy": {"type": strat, "size": 6, "warmup": 500}}
            if strat == "random":
                cfg["strategy"].pop("warmup")
            r = megasim.run(cfg)
            per_run = np.array(r["per_run"])
            n_run = per_run.sum(axis=1)
            mean_hits = (per_run * np.arange(7)).sum(axis=1) / n_run
            quadras = per_run[:, 4:].sum(axis=1) / n_run * 1000  # por 1.000 concursos pontuados
            out[f"{model_name}|{strat}"] = {
                "acertos_medio": float(mean_hits.mean()),
                "acertos_medio_ic": [float(mean_hits.mean() - 1.96 * mean_hits.std(ddof=1) / np.sqrt(len(mean_hits))),
                                     float(mean_hits.mean() + 1.96 * mean_hits.std(ddof=1) / np.sqrt(len(mean_hits)))],
                "quadras_ou_mais_por_mil_media": float(quadras.mean()),
                "quadras_ou_mais_por_mil_ic": [float(quadras.mean() - 1.96 * quadras.std(ddof=1) / np.sqrt(len(quadras))),
                                               float(quadras.mean() + 1.96 * quadras.std(ddof=1) / np.sqrt(len(quadras)))],
                "concursos_pontuados_por_carreira": int(n_run[0]),
            }
    return out


def run() -> dict:
    t0 = time.time()
    megasim.build()
    target, w = bias_model()
    res = {
        "validacao_n": 1_000_000_000,
        "validacao": validate_go(1_000_000_000),
        "benchmark": benchmark(),
        "vies": bias_scenario(target, w),
        "estrategias": strategies(w),
    }
    res["segundos"] = round(time.time() - t0, 1)
    RESULTS_JSON.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    return res


def render(res) -> tuple[str, str]:
    L = []
    w = L.append
    w("# Etapa 4 — motor de simulação Monte Carlo (Go)\n")
    w("Gerado por `python -m megasena.etapa4` (resultados em `reports/etapa4_resultados.json`). "
      "Contrato do motor em `go/SCHEMA.md`; dados vistos só até o concurso 3091.\n")

    v = res["validacao"]
    maxz = max(abs(r["z"]) for r in v)
    w("## 1. Validação contra as probabilidades exatas\n")
    w(f"{br_num(res['validacao_n'])} sorteios uniformes, apostas de 6 a 10 dezenas (seed {SEED}). "
      f"Maior |z| entre as 15 células: {br_num(maxz, 2)}; com 15 testes, o limiar de Bonferroni "
      f"a 5% é {br_num(stats.norm.isf(0.025 / 15), 2)}.\n")
    w("| Dezenas | Acertos | Observado | Esperado (exato) | z |")
    w("|---|---|---|---|---|")
    for r in v:
        w(f"| {r['k']} | {r['h']} | {br_num(r['obs'])} | {br_num(r['esperado'], 1)} | {br_num(r['z'], 2)} |")
    w("\nO motor também é testado contra o modelo ponderado exato (Plackett-Luce) e contra a "
      "implementação NumPy (`tests/test_weighted_megasim.py`, `go/internal/*/…_test.go`), e dá "
      "resultado idêntico com 1, 3 ou 8 workers.\n")

    b = res["benchmark"]
    cpus = b["machine"]["cpus"]
    w("## 2. Desempenho\n")
    w(f"NumPy: {br_num(b['numpy']['per_s'] / 1e6, 2)} milhões de sorteios/s. Go com 1 worker: "
      f"{br_num(b['go_1']['per_s'] / 1e6, 1)} milhões/s ({br_num(b['go_1']['per_s'] / b['numpy']['per_s'], 0)}×). "
      f"Go com {cpus} workers: {br_num(b[f'go_{cpus}']['per_s'] / 1e6, 1)} milhões/s "
      f"({br_num(b[f'go_{cpus}']['per_s'] / b['numpy']['per_s'], 0)}×). Detalhes em `reports/benchmark.md`.\n")

    vs = res["vies"]
    w("## 3. Cenário com viés (hipotético)\n")
    w("Modelo: as probabilidades de cada dezena são as médias a posteriori beta-binomiais de "
      f"1546–3091 ({pct(vs['p_min_max'][0])} a {pct(vs['p_min_max'][1])}), convertidas em pesos de "
      "sorteio. Fatores **exatos** (Plackett-Luce), não simulados. H1 não está confirmada.\n")
    w("| Aposta simples | Dezenas | Quadra | Quina | Sena |")
    w("|---|---|---|---|---|")
    for name, bet in (("mais favorecidas", vs["top6"]), ("menos favorecidas", vs["bottom6"])):
        f = vs["apostas"][name]
        w(f"| {name} | {' '.join(f'{x:02d}' for x in bet)} | {br_num(f['quadra'], 2)}× | "
          f"{br_num(f['quina'], 2)}× | {br_num(f['sena'], 2)}× |")
    sa = vs["sena_aleatorias"]
    w(f"\nEntre {br_num(sa['n'])} apostas simples sorteadas ao acaso, o fator da sena tem média "
      f"{br_num(sa['media'], 3)}, mediana {br_num(sa['p5_p50_p95'][1], 2)} e 90% entre "
      f"{br_num(sa['p5_p50_p95'][0], 2)} e {br_num(sa['p5_p50_p95'][2], 2)}. O máximo possível "
      f"(as 6 mais favorecidas) é {br_num(vs['sena_max_possivel'], 2)}×: mesmo no melhor caso, "
      f"a sena continuaria em 1 em {br_num(int(round(theory.TOTAL_COMBINATIONS / vs['sena_max_possivel'])))}.\n")
    w("O efeito no **valor esperado** depende de preço, rateio e acumulado, que exigem as regras "
      "atuais da Caixa; fica para a etapa 5.\n")

    st = res["estrategias"]
    w("## 4. Estratégias em \"carreiras\" de 3.091 concursos\n")
    w("2.000 carreiras por cenário; em quentes/frias os 500 primeiros concursos só acumulam "
      "frequências e não são pontuados. Acertos médios por concurso (o acaso dá 0,600) e "
      f"quadras ou mais por 1.000 concursos (o acaso dá {br_num(1000 * sum(float(theory.p_hits(6, j)) for j in (4, 5, 6)), 3)}).\n")
    w("| Mundo | Estratégia | Acertos médios | IC 95% | Quadras+ por 1.000 concursos | IC 95% |")
    w("|---|---|---|---|---|---|")
    label = {"random": "aleatória", "hot": "6 quentes", "cold": "6 frias"}
    for key, s in st.items():
        model_name, strat = key.split("|")
        w(f"| {model_name} | {label[strat]} | {br_num(s['acertos_medio'], 4)} | "
          f"{br_num(s['acertos_medio_ic'][0], 4)}–{br_num(s['acertos_medio_ic'][1], 4)} | "
          f"{br_num(s['quadras_ou_mais_por_mil_media'], 3)} | "
          f"{br_num(s['quadras_ou_mais_por_mil_ic'][0], 3)}–{br_num(s['quadras_ou_mais_por_mil_ic'][1], 3)} |")
    hu, hb = st["uniforme|hot"]["acertos_medio"], st["com viés|hot"]["acertos_medio"]
    w(f"\nNo mundo justo, quentes, frias e aleatória são equivalentes. No mundo com viés, seguir as "
      f"quentes sobe a média de {br_num(hu, 4)} para {br_num(hb, 4)} acerto por concurso: um "
      "ganho real, mas pequeno, e só existiria se H1 fosse verdadeira.\n")
    w(f"Tempo total: {br_num(res['segundos'], 0)} s.")

    m = res["benchmark"]["machine"]
    B = ["# Benchmark: Go × NumPy\n",
         "Gerado por `python -m megasena.etapa4`. Tarefa: sortear 6 de 60 e contar os acertos de "
         "uma aposta simples.\n",
         "| Implementação | Sorteios | Tempo (s) | Milhões de sorteios/s | Relação ao NumPy |",
         "|---|---|---|---|---|"]
    for key, name in (("numpy", "NumPy (vetorizado, 1 processo)"), ("go_1", "Go, 1 worker"),
                      (f"go_{cpus}", f"Go, {cpus} workers")):
        x = b[key]
        B.append(f"| {name} | {br_num(x['draws'])} | {br_num(x['seconds'], 2)} | "
                 f"{br_num(x['per_s'] / 1e6, 2)} | {br_num(x['per_s'] / b['numpy']['per_s'], 1)}× |")
    B += ["", "Máquina:", "",
          f"- CPUs lógicas: {m['cpus']}", f"- Plataforma: {m['platform']}",
          f"- Processador: {m['processor']}", f"- Python {m['python']}, NumPy {m['numpy']}",
          f"- {m['go']}", "",
          "Os tempos variam entre execuções e máquinas; a ordem de grandeza é o que importa. "
          "O NumPy sorteia por `argpartition` de uniformes (60 números por sorteio); o Go, por "
          "rejeição sobre bitmask (≈ 6,3 números por sorteio)."]
    return "\n".join(L) + "\n", "\n".join(B) + "\n"


def pct(x):
    return br_num(100 * x, 2) + "%"


if __name__ == "__main__":
    r = run()
    md, bench = render(r)
    (REPORTS / "etapa4.md").write_text(md)
    (REPORTS / "benchmark.md").write_text(bench)
    print("gravados reports/etapa4.md e reports/benchmark.md")
