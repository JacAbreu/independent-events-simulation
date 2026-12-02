"""Treina e avalia os modelos nas trilhas R, S0 e num banco de cenários S1.

Uso: python -m megalearn.treino [--reps-contagem 500] [--logistica N] [--boosting N]

R = concursos reais 1–3091; S0 = históricos justos; S1 = cenários com viés plantado,
em duas famílias, uma por aprendizado:
  todo     o viés existe ao longo de toda a história (constante, vários fracos, crescente);
  ponto    o viés existe de um concurso em diante: sorteado ao acaso em cada histórico, em 2013 ou recente.
Para cada modelo: ΔLL real e p contra S0; poder em cada cenário (fração dos históricos
acima do quantil 95% de S0); posição média das sorteadas.
Escolha (fixada antes de olhar os dados reais), uma por família: maior poder médio nos
cenários da família; diferença menor que 5 pontos é empate e fica o modelo mais simples.
Gera reports/treino.md e reports/treino.json, reports/avaliacao.md (Holm, posição, top-6) e
acrescenta uma linha em reports/treinos.jsonl (registro de execuções, só cresce).
Reaproveita históricos (data/synth) e pontuações (data/cache) de rodadas anteriores quando a
configuração e o código são os mesmos; mais históricos pedidos = só os que faltam são calculados.
Exploratório: concursos 1–3091 já analisados.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import time

import numpy as np

from megasena import io

from . import avaliacao, cache, data, golearn, hgb, models, registro, synth
from .controles import SEED_S0, SEED_S1

FRACOS = {10: 0.12, 5: 0.12, 53: 0.12, 26: 0.08, 21: 0.08, 33: 0.08}
# nome: família, viés (probabilidade de inclusão) e quando começa
CENARIOS = {
    "todo_forte": {"familia": "todo", "vies": {10: 0.13}},
    "todo_fracos": {"familia": "todo", "vies": FRACOS},
    "todo_crescente": {"familia": "todo", "vies": {10: 0.15}, "drift": True},     # 10% → 15% ao longo da história
    "ponto_aleatorio": {"familia": "ponto", "vies": {10: 0.13}, "change_range": (500, 2600)},
    "ponto_2013": {"familia": "ponto", "vies": {10: 0.13}, "change_at": 1545},
    "ponto_recente": {"familia": "ponto", "vies": {10: 0.14}, "change_at": 2590},
}
FAMILIAS = {"todo": "aprendizado do todo", "ponto": "aprendizado de um ponto em diante"}
# Recortes dos concursos reais, pontuados à parte (índices 0-based; os mesmos em S0/S1).
# "total" é o walk-forward inteiro (concursos 501–3091). O pré-2013 entra no treino de todos.
SEGMENTOS = {"desde_2013": "concursos 1546–3091", "virada": "Mega da Virada (18 concursos)"}
WORKERS = 4  # menos workers no Go = menos RAM; a CPU total é a mesma
REPORT_MD = data.ROOT / "reports" / "treino.md"
REPORT_JSON = data.ROOT / "reports" / "treino.json"
RUNS = data.ROOT / "reports" / "treinos.jsonl"
EVOLUCAO_MAX = 20
TIE = 0.05


def cpu_seconds() -> float:
    """CPU deste processo mais a dos filhos (o binário Go)."""
    me = resource.getrusage(resource.RUSAGE_SELF)
    ch = resource.getrusage(resource.RUSAGE_CHILDREN)
    return me.ru_utime + me.ru_stime + ch.ru_utime + ch.ru_stime


def peak_ram_mb() -> float:
    """Maior pico de RAM entre este processo e os filhos (ru_maxrss em KB no Linux)."""
    me = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    ch = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return round(max(me, ch) / 1024, 1)


def segment_indices(last: int = data.LAST_SEEN) -> dict[str, list[int]]:
    df = io.load_clean()
    df = df[df["Concurso"] <= last]
    return {"desde_2013": list(range(1545, last)),
            "virada": [int(c) - 1 for c in df.loc[df["virada"], "Concurso"]]}


SEG_IDX: dict[str, list[int]] = {}


def go_scores(path, histories, draws, specs) -> dict[str, list[dict]]:
    return golearn.evaluate({"input": str(path), "draws": draws, "histories": histories,
                             "models": specs, "workers": WORKERS, "segments": SEG_IDX})["scores"]


def dll(scores: list[dict]) -> np.ndarray:
    return np.array([s["delta_log_loss"] for s in scores])


def summarize(real: dict, s0: list[dict], s1: dict[str, list[dict]]) -> dict:
    z = dll(s0)
    r = real["delta_log_loss"]
    crit = float(np.quantile(z, 0.95))
    power = {c: float((dll(v) > crit).mean()) for c, v in s1.items()}
    fam = {f: float(np.mean([power[c] for c, d in CENARIOS.items() if d["familia"] == f])) for f in FAMILIAS}
    out = {"delta_ll_real": r, "p_vs_s0": float((1 + (z >= r).sum()) / (1 + len(z))),
           "power": power, "power_family": fam, "reps": len(z),
           "mean_rank_real": real["mean_rank"], "top6_real": real["top6_hits"],
           "coef_real": real.get("coef"),
           "coef_s0": [s["coef"] for s in s0] if real.get("coef") else None}
    segs = {}
    for g in SEGMENTOS:
        if "segments" not in real:
            break
        zg = np.array([x["segments"][g]["delta_log_loss"] for x in s0])
        rg = real["segments"][g]
        cg = float(np.quantile(zg, 0.95))
        segs[g] = {"delta_ll_real": rg["delta_log_loss"], "cells": rg["cells"],
                   "p_vs_s0": float((1 + (zg >= rg["delta_log_loss"]).sum()) / (1 + len(zg))),
                   "mean_rank_real": rg["mean_rank"],
                   "power_mean": float(np.mean([(np.array([x["segments"][g]["delta_log_loss"] for x in v]) > cg).mean()
                                                for v in s1.values()]))}
    out["segmentos"] = segs
    if "p_bias" in real or "change_at" in real or any("p_bias" in x for x in s0):
        out["cp_real"] = {"p_bias": real.get("p_bias", 0.0), "change_at": real.get("change_at", 0.0)}
        out["cp_s0"] = {"p_bias": float(np.mean([x.get("p_bias", 0.0) for x in s0]))}
        out["cp_s1"] = {c: {"p_bias": float(np.mean([x.get("p_bias", 0.0) for x in v])),
                            "change_at": float(np.mean([x.get("change_at", 0.0) for x in v]))}
                        for c, v in s1.items()}
    if "mean_window" in real:
        out["window_real"] = real["mean_window"]
        out["window_s0"] = float(np.mean([s.get("mean_window", 0) for s in s0]))
        out["window_s1"] = {c: float(np.mean([s.get("mean_window", 0) for s in v])) for c, v in s1.items()}
    return out


def choose(res: dict, family: str) -> str:
    order = [m["name"] for m in models.ALL]
    pw = {k: r["power_family"][family] for k, r in res.items()}
    best = max(pw, key=pw.get)
    for name in order:  # o mais simples que empata com o melhor
        if name in pw and pw[best] - pw[name] < TIE:
            return name
    return best


def describe(c: dict) -> str:
    if c.get("drift"):
        return "cresce do concurso 1 ao último"
    if c.get("change_range"):
        a, b = c["change_range"]
        return f"num concurso sorteado entre {a + 1} e {b} (um por histórico)"
    return f"a partir do concurso {c.get('change_at', 0) + 1}"


def load_runs() -> list[dict]:
    return registro.load(RUNS)


def run_record(res: dict, chosen: dict, meta: dict, av: dict, args: dict, stats: dict) -> dict:
    """Linha do registro de execuções: o essencial para ver a evolução entre rodadas."""
    holm = {(r["modelo"], r["recorte"]): r for r in av["linhas"]}
    mods = {}
    for name, r in res.items():
        rec = {g: {"delta_ll": r["segmentos"][g]["delta_ll_real"] if g != "total" else r["delta_ll_real"],
                   "p": r["segmentos"][g]["p_vs_s0"] if g != "total" else r["p_vs_s0"],
                   "p_holm": holm[(name, g)]["p_holm"] if (name, g) in holm else None}
               for g in ["total", *r.get("segmentos", {})]}
        mods[name] = {"poder": r["power_family"], "historicos": r["reps"], "recortes": rec}
    resultado = hashlib.sha256(json.dumps({"m": mods, "e": chosen}, sort_keys=True).encode()).hexdigest()[:16]
    return {"quando": time.strftime("%Y-%m-%dT%H:%M:%S"), "codigo": registro.code_version(),
            "megalearn": synth.binary_hash()[:16], "ultimo_concurso": meta["draws"], "args": args,
            "seeds": {"s0": SEED_S0, "s1": SEED_S1}, "cpu_s": meta["cpu"], "pico_ram_mb": meta["ram_mb"],
            "historicos": stats, "escolhido": chosen, "testes_resistem_holm": sum(r["resiste"] for r in av["linhas"]),
            "testes": av["testes"], "white": av["white"], "resultado": resultado, "modelos": mods}


def evolution(runs: list[dict]) -> list[str]:
    pt = lambda x, d=1: f"{x:.{d}f}".replace(".", ",")  # noqa: E731
    if not runs:
        return []
    L = ["", "## Evolução entre rodadas", "",
         f"Uma linha por execução de `make treinar` (`reports/treinos.jsonl`, só cresce; últimas {EVOLUCAO_MAX}). "
         "Mesmo código, dados e históricos devem dar o mesmo resultado (coluna Resultado). "
         "Evidência nova só aparece quando entram concursos novos.", "",
         "| Quando | Código | Último concurso | Pontuações (reaproveitadas / calculadas) | CPU | RAM | "
         "Escolhido (todo) | Poder todo | Poder ponto | p total | Resistem a Holm | p White | Resistem (White) | Resultado |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    prev = None
    rows = []
    for r in runs:
        m = r["escolhido"]["todo"]
        mm = r["modelos"][m]
        same = prev is not None and prev["resultado"] == r["resultado"]
        entrada = lambda x: (x["ultimo_concurso"], x["codigo"], x["megalearn"], x["args"])  # noqa: E731
        changed = prev is not None and entrada(prev) != entrada(r)
        tag = "igual à anterior" if same else ("novo (dados, código ou históricos mudaram)" if changed
                                                 else "**diferente com mesma entrada: investigar**")
        if prev is None:
            tag = "primeira"
        h = r["historicos"]
        rows.append(f"| {r['quando'].replace('T', ' ')[:16]} | {r['codigo']} | {r['ultimo_concurso']} | "
                    f"{h.get('reaproveitados', 0)} / {h.get('avaliados', 0)} | {r['cpu_s']} s | {pt(r['pico_ram_mb'], 0)} MB | "
                    f"{m} | {pt(100 * mm['poder']['todo'])}% | {pt(100 * mm['poder']['ponto'])}% | "
                    f"{pt(mm['recortes']['total']['p'], 3)} | {r['testes_resistem_holm']} de {r['testes']} | "
                    + (f"{pt(r['white']['p'], 3)} | {r['white']['resistem']} de {r['white']['testes']} | "
                       if r.get("white") else "– | – | ") + f"{tag} |")
        prev = r
    return L + rows[-EVOLUCAO_MAX:]


def report(res: dict, chosen: dict[str, str], meta: dict, runs: list[dict] | None = None) -> str:
    pt = lambda x, d=1: f"{x:.{d}f}".replace(".", ",")  # noqa: E731
    sci = lambda x: f"{x:.2e}".replace(".", ",")  # noqa: E731
    cen = list(CENARIOS)
    lines = ["# Treino dos modelos (exploratório)", "",
             f"Gerado por `python -m megalearn.treino` em {meta['quando']} ({meta['cpu']} s de CPU, "
             f"pico de {meta.get('ram_mb', 0):.0f} MB). Concursos reais 1–{meta['draws']}. "
             f"Históricos sintéticos: {meta.get('reaproveitados', 0)} pontuações reaproveitadas de rodadas "
             f"anteriores, {meta.get('avaliados', 0)} calculadas agora.", "",
             "## Cenários sintéticos (viés plantado)", "",
             "| Cenário | Aprendizado | Viés (probabilidade de inclusão) | Quando |", "|---|---|---|---|"]
    for c, d in CENARIOS.items():
        desc = ", ".join(f"{k:02d}: {pt(100 * p)}%" for k, p in d["vies"].items())
        lines.append(f"| {c} | {FAMILIAS[d['familia']]} | {desc} | {describe(d)} |")
    lines += ["", "## Poder por cenário", "",
              "Poder = fração dos históricos do cenário em que o modelo supera o quantil 95% do "
              "ΔLL em S0 (históricos justos). Falso positivo fixado em 5%: poder ≈ 5% é cegueira.", "",
              "| Modelo | Históricos | " + " | ".join(cen) + " | Média do todo | Média de um ponto em diante |",
              "|---|---|" + "---|" * (len(cen) + 2)]
    for name, r in res.items():
        marks = [FAMILIAS[f] for f, m in chosen.items() if m == name]
        mark = f" **(escolhido: {', '.join(marks)})**" if marks else ""
        lines.append(f"| {name}{mark} | {r['reps']} | "
                     + " | ".join(f"{pt(100 * r['power'][c])}%" for c in cen)
                     + f" | {pt(100 * r['power_family']['todo'])}% | {pt(100 * r['power_family']['ponto'])}% |")
    lines += ["", "## Nos concursos reais (1–3091)", "",
              "ΔLL = log-loss do nulo − do modelo, por célula (positivo = melhor); p contra S0. "
              "Posição média das sorteadas no ranking: acaso = 30,5. Acertos das 6 mais prováveis: acaso = 0,6.", "",
              "| Modelo | ΔLL real | p (vs S0) | Posição média | Acertos top-6 |", "|---|---|---|---|---|"]
    for name, r in res.items():
        lines.append(f"| {name} | {sci(r['delta_ll_real'])} | {pt(r['p_vs_s0'], 3)} | "
                     f"{pt(r['mean_rank_real'], 2)} | {pt(r['top6_real'], 3)} |")
    lines += ["", "## Os mesmos modelos em recortes dos concursos reais", "",
              "O modelo aprende sempre com todo o passado disponível; muda só quais concursos são pontuados. "
              "p contra S0 no mesmo recorte. Poder médio = fração dos históricos dos 6 cenários acima do "
              "quantil 95% de S0 nesse recorte: mostra o quanto cada recorte consegue ver.", "",
              "| Modelo | Total: ΔLL | p | poder médio | " + " | ".join(f"{SEGMENTOS[g]}: ΔLL | p | poder médio" for g in SEGMENTOS) + " |",
              "|---|---|---|---|" + "---|---|---|" * len(SEGMENTOS)]
    for name, r in res.items():
        if not r.get("segmentos"):
            continue
        cells = [f"{sci(r['segmentos'][g]['delta_ll_real'])} | {pt(r['segmentos'][g]['p_vs_s0'], 3)} | "
                 f"{pt(100 * r['segmentos'][g]['power_mean'])}%" for g in SEGMENTOS]
        tot = np.mean(list(r["power"].values()))
        lines.append(f"| {name} | {sci(r['delta_ll_real'])} | {pt(r['p_vs_s0'], 3)} | {pt(100 * tot)}% | "
                     + " | ".join(cells) + " |")
    lines += ["", "A Mega da Virada tem só 18 concursos (1.080 células, contra 155 mil no total): compare o "
              "poder médio dela com o do total. O que muda na Virada é sobretudo o comportamento dos "
              "apostadores (não acumula, muito mais apostas), que afeta a divisão do prêmio (etapa 5 do "
              "explorer); se o equipamento ou o procedimento do sorteio difere, está a verificar."]
    au = res.get("bayes_auto")
    if au and "window_real" in au:
        lines += ["", "## Janela que o bayes_auto aprendeu (média por bloco, em concursos)", "",
                  "| Reais | S0 (justo) | " + " | ".join(cen) + " |", "|---|---|" + "---|" * len(cen),
                  f"| {au['window_real']:.0f} | {au['window_s0']:.0f} | "
                  + " | ".join(f"{au['window_s1'][c]:.0f}" for c in cen) + " |"]
    cp = res.get("bayes_ponto")
    if cp and "cp_real" in cp:
        lines += ["", "## Onde o bayes_ponto põe o ponto de mudança (no último bloco)", "",
                  "P(viés) = probabilidade a posteriori de haver mudança (contra \"sempre justo\"); ponto = "
                  "concurso médio em que o viés começaria, dado que há viés. Em S0 e S1, média entre os históricos. "
                  "Nos cenários, o ponto plantado: todo = 1; ponto_2013 = 1546; ponto_recente = 2591; aleatório = "
                  "entre 501 e 2600 (média ≈ 1550).", "",
                  "| Trilha | P(viés) | Ponto (concurso) |", "|---|---|---|",
                  f"| Reais | {pt(100 * cp['cp_real']['p_bias'])}% | {cp['cp_real']['change_at'] + 1:.0f} |",
                  f"| S0 (justo) | {pt(100 * cp['cp_s0']['p_bias'])}% | – |"]
        lines += [f"| {c} | {pt(100 * v['p_bias'])}% | {v['change_at'] + 1:.0f} |" for c, v in cp["cp_s1"].items()]
    lg = res.get("logistica")
    if lg and lg["coef_real"]:
        from_s0 = np.array(lg["coef_s0"])
        k = len(from_s0)
        lines += ["", "## Pesos da regressão logística (concursos reais × S0)", "",
                  f"p = fração dos {k} históricos S0 com peso tão ou mais distante da mediana de S0. "
                  "Bonferroni com 8 coeficientes: p < 0,0063.", "",
                  "| Atributo | Peso real | Mediana em S0 | p (vs S0) |", "|---|---|---|---|"]
        for j, nm in enumerate(["intercepto"] + meta["features"]):
            col = from_s0[:, j]
            med = float(np.median(col))
            v = lg["coef_real"][j]
            p = (1 + (np.abs(col - med) >= abs(v - med)).sum()) / (1 + k)
            lines.append(f"| {nm} | {v:+.4f} | {med:+.4f} | {pt(p, 3)} |".replace(".", ","))
    lines += ["", "## Modelos escolhidos para o palpite", "",
              f"Regra fixada antes de rodar, uma por aprendizado: maior poder médio nos cenários da "
              f"família; empate abaixo de {int(TIE * 100)} pontos fica com o mais simples; os dados "
              "reais não entram. O `palpite` registra os dois.", ""]
    lines += [f"- {FAMILIAS[f].capitalize()}: **{m}**" for f, m in chosen.items()]
    lines += ["", "Correção conjunta (Holm), posição média e acertos do top-6 com z: `reports/avaliacao.md`."]
    lines += evolution(runs or [])
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m megalearn.treino", description=__doc__.split("\n\n")[0])
    ap.add_argument("--reps-contagem", type=int, default=500, help="históricos por trilha, modelos de contagem")
    ap.add_argument("--logistica", type=int, default=0, metavar="N",
                    help="inclui a regressão logística com N históricos por trilha (~0,5 s de CPU cada; "
                         "na rodada de 01/12/2026 teve pouco poder)")
    ap.add_argument("--boosting", type=int, default=0, metavar="N",
                    help="inclui o boosting com N históricos por trilha (caro: ~3,4 s de CPU cada)")
    a = ap.parse_args(argv)
    t0 = cpu_seconds()

    d = data.real_draws()
    n = len(d)
    real_masks = data.to_masks(d)
    real_path = data.write(data.SYNTH_DIR / f"real_1_{n}.u64", real_masks)
    SEG_IDX.update(segment_indices(n))
    reps = max(a.reps_contagem, a.logistica, a.boosting)
    # o histórico h depende só de (seed, h): os primeiros k servem a qualquer modelo,
    # e o arquivo é reaproveitado ou complementado entre rodadas
    s0 = synth.generate("s0_justo", SEED_S0, reps, n)
    s1 = {c: synth.generate(f"s1_{c}", SEED_S1 + k, reps, n, bias=d["vies"],
                            change_at=d.get("change_at", 0), change_range=d.get("change_range"),
                            drift=d.get("drift", False))
          for k, (c, d) in enumerate(CENARIOS.items())}

    stats: dict = {}
    nulo: dict = {}  # ΔLL de cada histórico justo, por modelo e recorte (reality check de White)

    def keep_null(name, z):
        nulo[name] = {"total": [x["delta_log_loss"] for x in z]}
        for g in SEGMENTOS:
            if all("segments" in x for x in z):
                nulo[name][g] = [x["segments"][g]["delta_log_loss"] for x in z]

    def go_track(specs, k):
        real = go_scores(real_path, 1, n, specs)
        z = cache.scores(s0, k, n, specs, SEG_IDX, WORKERS, stats)
        for m in specs:
            keep_null(m["name"], z[m["name"]])
        b = {c: cache.scores(p, k, n, specs, SEG_IDX, WORKERS, stats) for c, p in s1.items()}
        return {m["name"]: summarize(real[m["name"]][0], z[m["name"]], {c: b[c][m["name"]] for c in b})
                for m in specs}

    print(f"Modelos de contagem (Go, {a.reps_contagem} históricos por trilha)...", flush=True)
    res = go_track(models.COUNTING, a.reps_contagem)
    if a.logistica:
        print(f"Regressão logística (Go, {a.logistica} históricos por trilha)...", flush=True)
        res |= go_track([models.LOGISTIC], a.logistica)

    if a.boosting:
        print(f"Boosting (Python, {a.boosting} históricos por trilha)...", flush=True)
        sp, k = models.BOOSTING, a.boosting

        def hgb_track(path, name, hist):
            f = hgb.features(path, n, hist, data.SYNTH_DIR / f"f_{name}.f32")
            m = data.read(path, n)
            return [hgb.run(sp, f[h], m[h]) for h in range(hist)]

        z = hgb_track(s0, "s0", k)
        keep_null(sp["name"], z)
        res[sp["name"]] = summarize(hgb_track(real_path, "real", 1)[0], z,
                                    {c: hgb_track(p, c, k) for c, p in s1.items()})

    chosen = {f: choose(res, f) for f in FAMILIAS}
    if a.boosting:
        stats["avaliados"] = stats.get("avaliados", 0) + a.boosting * (1 + len(s1))  # boosting não usa cache
    meta = {"quando": time.strftime("%d/%m/%Y %H:%M"), "cpu": round(cpu_seconds() - t0), "draws": n,
            "ram_mb": peak_ram_mb(), **stats,
            "features": ["log1p_atraso", "taxa_10", "taxa_50", "taxa_100", "taxa_500",
                         "taxa_total", "saiu_anterior"]}
    slim = {k: {kk: v for kk, v in r.items() if kk != "coef_s0"} for k, r in res.items()}
    treino = {"escolhido": chosen, "meta": meta, "cenarios": CENARIOS, "modelos": slim}
    REPORT_JSON.write_text(json.dumps(treino, indent=1))
    null = {"quando": meta["quando"], "s0": nulo}
    avaliacao.NULL_PATH.parent.mkdir(parents=True, exist_ok=True)
    avaliacao.NULL_PATH.write_text(json.dumps(null))
    av = avaliacao.write(json.loads(json.dumps(treino)), null)  # chaves como no arquivo
    args = {"reps_contagem": a.reps_contagem, "logistica": a.logistica, "boosting": a.boosting}
    registro.append(run_record(res, chosen, meta, av, args, stats), RUNS)
    REPORT_MD.write_text(report(res, chosen, meta, load_runs()))
    print()
    print(REPORT_MD.read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
