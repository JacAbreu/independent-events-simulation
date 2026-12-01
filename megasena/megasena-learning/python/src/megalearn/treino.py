"""Treina e avalia todos os modelos nas três trilhas e escolhe o modelo do `palpite`.

Uso: python -m megalearn.treino [--reps-logistica 200] [--reps-boosting 20]

Trilhas: R (concursos reais 1–3091), S0 (históricos justos), S1 (viés plantado:
dezena 10 com 13% a partir do concurso 1546). Para cada modelo:
  ΔLL real e p contra S0; poder em S1 (fração acima do quantil 95% de S0);
  posição média das sorteadas e acertos das 6 mais prováveis nos dados reais.
Escolha (definida antes de olhar os dados reais): maior poder em S1; diferença
menor que 5 pontos é empate e fica o modelo mais simples. Os dados reais não
entram na escolha. Gera reports/treino.md e reports/treino.json.
Exploratório: usa os concursos 1–3091, já analisados.
"""

from __future__ import annotations

import argparse
import json
import resource
import time

import numpy as np

from . import data, golearn, hgb, models, synth
from .controles import CHANGE_AT, SEED_S0, SEED_S1

BIAS = {10: 0.13}
REPORT_MD = data.ROOT / "reports" / "treino.md"
REPORT_JSON = data.ROOT / "reports" / "treino.json"
TIE = 0.05


def cpu_seconds() -> float:
    """CPU deste processo mais a dos filhos (o binário Go)."""
    me = resource.getrusage(resource.RUSAGE_SELF)
    ch = resource.getrusage(resource.RUSAGE_CHILDREN)
    return me.ru_utime + me.ru_stime + ch.ru_utime + ch.ru_stime


def go_scores(path, histories, draws, specs) -> dict[str, list[dict]]:
    return golearn.evaluate({"input": str(path), "draws": draws, "histories": histories,
                             "models": specs})["scores"]


def summarize(real: dict, s0: list[dict], s1: list[dict]) -> dict:
    z = np.array([s["delta_log_loss"] for s in s0])
    b = np.array([s["delta_log_loss"] for s in s1])
    r = real["delta_log_loss"]
    crit = float(np.quantile(z, 0.95))
    return {"delta_ll_real": r, "p_vs_s0": float((1 + (z >= r).sum()) / (1 + len(z))),
            "power_s1": float((b > crit).mean()), "reps": len(z),
            "mean_rank_real": real["mean_rank"], "top6_real": real["top6_hits"],
            "mean_rank_s1": float(np.mean([s["mean_rank"] for s in s1])),
            "top6_s1": float(np.mean([s["top6_hits"] for s in s1])),
            "coef_real": real.get("coef"),
            "coef_s0": [s["coef"] for s in s0] if real.get("coef") else None}


def choose(res: dict) -> str:
    order = [m["name"] for m in models.ALL]
    best = max(res, key=lambda k: res[k]["power_s1"])
    for name in order:  # o mais simples que empata com o melhor
        if name in res and res[best]["power_s1"] - res[name]["power_s1"] < TIE:
            return name
    return best


def report(res: dict, chosen: str, meta: dict) -> str:
    pt = lambda x, d=1: f"{x:.{d}f}".replace(".", ",")  # noqa: E731
    sci = lambda x, d=2: f"{x:+.{d}f}".replace(".", ",") if d == 4 else f"{x:.{d}e}".replace(".", ",")  # noqa: E731
    lines = ["# Treino dos modelos (exploratório)", "",
             f"Gerado por `python -m megalearn.treino` em {meta['quando']} ({meta['cpu']} s de CPU). "
             f"Concursos reais 1–{meta['draws']}; S1 com viés {BIAS} a partir do concurso {CHANGE_AT + 1}.", "",
             "ΔLL = log-loss do nulo − log-loss do modelo, por célula (positivo = melhor). "
             "Poder = fração dos históricos S1 acima do quantil 95% de S0. "
             "Posição média das sorteadas no ranking: acaso = 30,5. Acertos das 6 mais prováveis: acaso = 0,6.", "",
             "| Modelo | Históricos S0/S1 | ΔLL real | p (vs S0) | Poder em S1 | Posição média real | Acertos top-6 real | Posição média S1 |",
             "|---|---|---|---|---|---|---|---|"]
    for name, r in res.items():
        mark = " **(escolhido)**" if name == chosen else ""
        lines.append(f"| {name}{mark} | {r['reps']} | {sci(r['delta_ll_real'])} | {pt(r['p_vs_s0'], 3)} | "
                     f"{pt(100 * r['power_s1'])}% | {pt(r['mean_rank_real'], 2)} | {pt(r['top6_real'], 3)} | "
                     f"{pt(r['mean_rank_s1'], 2)} |")
    lg = res.get("logistica")
    if lg and lg["coef_real"]:
        from_s0 = np.array(lg["coef_s0"])
        k = len(from_s0)
        lines += ["", "## Pesos da regressão logística (último ajuste, concursos reais × S0)", "",
                  "Se uma crença de apostador funcionasse, o peso real destoaria dos pesos obtidos em "
                  f"históricos justos (S0, {k} históricos). p = fração de S0 com peso tão ou mais distante "
                  "da mediana de S0 (bilateral). Com 8 coeficientes, Bonferroni exige p < 0,05/8 = 0,0063.", "",
                  "| Atributo | Peso real | Mediana em S0 | p (vs S0) | Passa Bonferroni? |",
                  "|---|---|---|---|---|"]
        names = ["intercepto"] + meta["features"]
        for j, nm in enumerate(names):
            col = from_s0[:, j]
            med = float(np.median(col))
            v = lg["coef_real"][j]
            p = (1 + (np.abs(col - med) >= abs(v - med)).sum()) / (1 + k)
            lines.append(f"| {nm} | {sci(v, 4)} | {sci(med, 4)} | {pt(p, 3)} | {'sim' if p < 0.05 / 8 else 'não'} |")
    lines += ["", "## Escolha do modelo do palpite", "",
              f"Regra fixada antes de rodar: maior poder em S1, empate abaixo de {int(TIE * 100)} pontos fica com o "
              f"mais simples; os dados reais não entram. Escolhido: **{chosen}**.", "",
              "Poder baixo quer dizer que, mesmo com um viés real de 10% → 13% numa dezena desde 2013, o "
              "modelo quase sempre não o veria. Nesse caso, ΔLL real ≤ 0 não prova que o sorteio é justo."]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m megalearn.treino", description=__doc__.split("\n\n")[0])
    ap.add_argument("--reps-contagem", type=int, default=1000)
    ap.add_argument("--reps-logistica", type=int, default=200)
    ap.add_argument("--reps-boosting", type=int, default=20)
    a = ap.parse_args(argv)
    t0 = cpu_seconds()

    d = data.real_draws()
    n = len(d)
    real_masks = data.to_masks(d)
    real_path = data.write(data.SYNTH_DIR / f"real_1_{n}.u64", real_masks)
    reps = max(a.reps_contagem, a.reps_logistica, a.reps_boosting)
    # o histórico h depende só de (seed, h): gerar o máximo serve para todos os modelos
    s0 = synth.generate(f"s0_justo_{reps}", SEED_S0, reps, n)
    s1 = synth.generate(f"s1_vies_{reps}", SEED_S1, reps, n, bias=BIAS, change_at=CHANGE_AT)

    res: dict[str, dict] = {}
    print("Modelos de contagem (Go)...", flush=True)
    r_real = go_scores(real_path, 1, n, models.COUNTING)
    r0 = go_scores(s0, a.reps_contagem, n, models.COUNTING)
    r1 = go_scores(s1, a.reps_contagem, n, models.COUNTING)
    for m in models.COUNTING:
        res[m["name"]] = summarize(r_real[m["name"]][0], r0[m["name"]], r1[m["name"]])

    print(f"Regressão logística (Go, {a.reps_logistica} históricos por controle)...", flush=True)
    lg = [models.LOGISTIC]
    nm = models.LOGISTIC["name"]
    res[nm] = summarize(go_scores(real_path, 1, n, lg)[nm][0],
                        go_scores(s0, a.reps_logistica, n, lg)[nm], go_scores(s1, a.reps_logistica, n, lg)[nm])

    print(f"Boosting (Python, {a.reps_boosting} históricos por controle)...", flush=True)
    sp = models.BOOSTING
    fdir = data.SYNTH_DIR
    k = a.reps_boosting
    f_real = hgb.features(real_path, n, 1, fdir / "f_real.f32")
    f0 = hgb.features(s0, n, k, fdir / "f_s0.f32")
    f1 = hgb.features(s1, n, k, fdir / "f_s1.f32")
    m0 = data.read(s0, n)
    m1 = data.read(s1, n)
    res[sp["name"]] = summarize(hgb.run(sp, f_real[0], real_masks),
                                [hgb.run(sp, f0[h], m0[h]) for h in range(k)],
                                [hgb.run(sp, f1[h], m1[h]) for h in range(k)])

    chosen = choose(res)
    meta = {"quando": time.strftime("%d/%m/%Y %H:%M"), "cpu": round(cpu_seconds() - t0),
            "draws": n, "features": ["log1p_atraso", "taxa_10", "taxa_50", "taxa_100", "taxa_500",
                                     "taxa_total", "saiu_anterior"]}
    REPORT_MD.write_text(report(res, chosen, meta))
    slim = {k: {kk: v for kk, v in r.items() if kk != "coef_s0"} for k, r in res.items()}
    REPORT_JSON.write_text(json.dumps({"escolhido": chosen, "meta": meta, "modelos": slim}, indent=1))
    print()
    print(REPORT_MD.read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
