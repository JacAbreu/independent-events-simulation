"""Houve aprendizado? Leitura do reports/treino.json com correção conjunta.

Não roda modelo nenhum: lê o resultado do `make treinar` e responde, nos concursos
reais, a três perguntas:

1. O ΔLL contra os históricos justos (S0) resiste à correção conjunta sobre todos os
   testes (modelos × recortes)? Duas correções:
   - Holm (1979): só usa os p-valores; válida sob qualquer dependência, conservadora.
   - Reality check de White (2000), na versão passo a passo de Romano e Wolf (2005):
     compara o máximo do ΔLL padronizado entre os testes com o máximo em cada histórico
     justo. Como cada histórico de S0 passa por todos os modelos e recortes, a
     correlação entre os testes entra na distribuição nula (precisa das pontuações
     por histórico, gravadas pelo treino em data/cache/nulo_s0.json).
2. As dezenas sorteadas ficam melhor posicionadas no ranking do modelo que ao acaso
   (posição média; acaso = 30,5)?
3. As 6 dezenas mais prováveis acertam mais que o acaso (0,6 por concurso)?

Além dos p-valores, dá o tamanho do efeito: IC 95% do ΔLL por bootstrap sobre concursos
(reamostra os concursos pontuados com reposição, B = 2000, seed fixa; percentis 2,5 e 97,5).
Reamostra concursos, não dezenas: dentro de um concurso as 60 dezenas não são independentes
(somam 6). O IC vem do ΔLL de cada concurso, que o Go devolve com `per_draw` (uma avaliação
dos concursos reais, segundos de CPU). Não corrige a escolha entre testes: quem responde
"é acaso?" continuam sendo S0, Holm e White.

Os z das perguntas 2 e 3 usam a distribuição exata sob o nulo: o modelo só usa
concursos anteriores, então a posição de cada dezena sorteada é uniforme em 1..60
(sem reposição dentro do concurso) e os acertos do top-6 são hipergeométricos.

Exploratório: concursos 1–3091 já analisados. Gera reports/avaliacao.md e .json.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime

import numpy as np

from . import data, golearn, models

TREINO_JSON = data.ROOT / "reports" / "treino.json"
REPORT_MD = data.ROOT / "reports" / "avaliacao.md"
REPORT_JSON = data.ROOT / "reports" / "avaliacao.json"
NULL_PATH = data.ROOT / "data" / "cache" / "nulo_s0.json"  # gravado pelo treino; refeito por `make treinar`
ALPHA = 0.05
N, K = 60, 6
RANK_MEAN = (N + 1) / 2
# variância da média das K posições num concurso (amostra sem reposição de 1..N)
RANK_VAR_DRAW = (N * N - 1) / 12 / K * (N - K) / (N - 1)
TOP6_MEAN = K * K / N
TOP6_VAR_DRAW = K * (K / N) * (1 - K / N) * (N - K) / (N - 1)
BOOT_B = 2000
BOOT_SEED = 20261208
SEG_LABEL = {"total": "total", "desde_2013": "concursos 1546–3091", "virada": "Mega da Virada"}


def holm(p: dict) -> dict:
    """p ajustado por Holm (monótono), mesma chave de entrada."""
    order = sorted(p, key=p.get)
    m, out, run = len(order), {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[k]))
        out[k] = run
    return out


def reality_check(real: dict, null: dict) -> dict:
    """Reality check de White (2000) com o passo a passo de Romano e Wolf (2005).

    real: teste → ΔLL real; null: teste → ΔLL em cada histórico justo (mesmos
    históricos em todos os testes, na mesma ordem). Cada teste é padronizado pela
    média e desvio em S0, para recortes de escalas diferentes (a Virada tem 18
    concursos) não dominarem o máximo. p ajustado do teste j = fração dos históricos
    em que o máximo padronizado, entre os testes ainda não rejeitados, alcança t_j;
    monótono na ordem de t. O p do primeiro passo é o do reality check.
    """
    keys = list(real)
    h = min(len(null[k]) for k in keys)
    z = np.array([null[k][:h] for k in keys], dtype=float)
    mu, sd = z.mean(axis=1), z.std(axis=1, ddof=1)
    t = (np.array([real[k] for k in keys]) - mu) / sd
    zs = (z - mu[:, None]) / sd[:, None]
    order = np.argsort(-t, kind="stable")
    adj, run = {}, 0.0
    for j, i in enumerate(order):
        mx = zs[order[j:]].max(axis=0)
        run = max(run, float((1 + (mx >= t[i]).sum()) / (1 + h)))
        adj[keys[i]] = run
    best = keys[order[0]]
    return {"p": adj[best], "melhor": best, "t_max": float(t[order[0]]), "historicos": h,
            "t": {k: float(t[n]) for n, k in enumerate(keys)}, "p_stepm": adj}


def load_null(path=NULL_PATH) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def z_rank(mean_rank: float, draws: int) -> float:
    return (mean_rank - RANK_MEAN) / math.sqrt(RANK_VAR_DRAW / draws)


def z_top6(hits: float, draws: int) -> float:
    return (hits - TOP6_MEAN) / math.sqrt(TOP6_VAR_DRAW / draws)


def bootstrap_ci(x: np.ndarray, b: int = BOOT_B, seed: int = BOOT_SEED, chunk: int = 250) -> tuple[float, float]:
    """IC 95% percentil da média de x, reamostrando os elementos (concursos) com reposição.

    Em blocos de `chunk` reamostras, para não alocar b × len(x) índices de uma vez.
    """
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    means = np.concatenate([x[rng.integers(0, len(x), (min(chunk, b - i), len(x)))].mean(axis=1)
                            for i in range(0, b, chunk)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def real_per_draw(treino: dict) -> dict[str, np.ndarray]:
    """ΔLL de cada concurso pontuado nos concursos reais, por modelo (só os modelos do Go)."""
    names = [n for n in treino["modelos"] if models.spec(n)["type"] in models.GO_TYPES]
    d = data.real_draws(treino["meta"]["draws"])
    path = data.write(data.SYNTH_DIR / f"real_1_{len(d)}.u64", data.to_masks(d))
    out = golearn.evaluate({"input": str(path), "draws": len(d), "histories": 1, "workers": 1,
                            "models": [models.spec(n) for n in names], "per_draw": True})["scores"]
    return {n: np.array(out[n][0]["per_draw"]) for n in names}


def segment_positions(n_draws: int, n_scored: int) -> dict[str, np.ndarray]:
    """Posições, no vetor per_draw, dos concursos de cada recorte (o vetor começa no 1º pontuado)."""
    from .treino import segment_indices
    first = n_draws - n_scored
    segs = {"total": np.arange(n_scored)}
    for g, idx in segment_indices(n_draws).items():
        segs[g] = np.array([t - first for t in idx if t >= first])
    return segs


def evaluate(treino: dict, null: dict | None = None, per_draw: dict | None = None) -> dict:
    total_draws = treino["meta"]["draws"] - models._WF["train"]
    rows, pvals = [], {}
    for name, r in treino["modelos"].items():
        segs = {"total": {**r, "cells": total_draws * N}} | r.get("segmentos", {})
        floor = 1 / (r["reps"] + 1)
        for g, s in segs.items():
            draws = round(s["cells"] / N)
            row = {"modelo": name, "recorte": g, "concursos": draws,
                   "delta_ll": s["delta_ll_real"], "nats_total": s["delta_ll_real"] * s["cells"],
                   "p": s["p_vs_s0"], "no_piso": s["p_vs_s0"] <= floor + 1e-12,
                   "posicao_media": s["mean_rank_real"], "z_posicao": z_rank(s["mean_rank_real"], draws)}
            if g == "total":
                row["acertos_top6"] = r["top6_real"]
                row["z_top6"] = z_top6(r["top6_real"], draws)
            rows.append(row)
            pvals[(name, g)] = s["p_vs_s0"]
    adj = holm(pvals)
    pos = None
    for row in rows:
        x = (per_draw or {}).get(row["modelo"])
        if x is None:
            continue
        pos = pos or segment_positions(treino["meta"]["draws"], len(x))
        xs = x[pos[row["recorte"]]]
        if len(xs) != row["concursos"] or abs(xs.mean() - row["delta_ll"]) > 1e-9:
            raise RuntimeError(f"ΔLL por concurso não confere com o treino: {row['modelo']} {row['recorte']} "
                               f"({len(xs)} concursos, média {xs.mean():.3e}; treino {row['concursos']}, "
                               f"{row['delta_ll']:.3e}). Rode `make treinar` de novo.")
        row["ic95"] = bootstrap_ci(xs)
    for row in rows:
        row["p_holm"] = adj[(row["modelo"], row["recorte"])]
        row["resiste"] = row["p_holm"] < ALPHA
    out = {"linhas": rows, "testes": len(pvals), "alpha": ALPHA,
           "piso_p": 1 / (next(iter(treino["modelos"].values()))["reps"] + 1), "white": None,
           "bootstrap": {"b": BOOT_B, "seed": BOOT_SEED} if per_draw else None}
    if null and null.get("quando") == treino["meta"]["quando"]:
        real = {(r["modelo"], r["recorte"]): r["delta_ll"] for r in rows
                if r["recorte"] in null["s0"].get(r["modelo"], {})}
        rc = reality_check(real, {k: null["s0"][k[0]][k[1]] for k in real})
        for row in rows:
            k = (row["modelo"], row["recorte"])
            if k in rc["p_stepm"]:
                row["t"], row["p_stepm"] = rc["t"][k], rc["p_stepm"][k]
                row["resiste_stepm"] = row["p_stepm"] < ALPHA
        out["white"] = {"p": rc["p"], "melhor": {"modelo": rc["melhor"][0], "recorte": rc["melhor"][1]},
                        "t_max": rc["t_max"], "historicos": rc["historicos"], "testes": len(real),
                        "resistem": sum(r.get("resiste_stepm", False) for r in rows)}
    return out


def ic_summary(rows: list[dict]) -> str:
    """Leitura conjunta do IC (tamanho do efeito) com o p contra S0 (é acaso?)."""
    ic = [r for r in rows if "ic95" in r and r["recorte"] != "virada"]
    if not ic:
        return "- **Tamanho do efeito:** IC do ΔLL não calculado."
    zero = sum(r["ic95"][0] <= 0 for r in ic)
    return (f"- **Tamanho do efeito (IC 95% do ΔLL, bootstrap sobre concursos):** {zero} de {len(ic)} intervalos "
            "(total e desde 2013) contêm o zero, inclusive nas linhas que resistem ao Holm. As duas leituras "
            "respondem perguntas diferentes: o p contra S0 pergunta se um sorteio justo produziria este ΔLL (num "
            "histórico justo o modelo quase não se afasta de 10%, e o ΔLL fica muito concentrado); o IC pergunta "
            "se, com as probabilidades que o modelo deu de fato, o ganho sobre o nulo é seguramente positivo. "
            "Resumo: há evidência de que as frequências do passado não foram uniformes, mas não de que as "
            "previsões do modelo batam o 10% com folga." if zero else
            f"- **Tamanho do efeito (IC 95% do ΔLL, bootstrap sobre concursos):** nenhum dos {len(ic)} intervalos "
            "(total e desde 2013) contém o zero.")


def fmt(x: float, d: int = 3) -> str:
    return f"{x:.{d}f}".replace(".", ",")


def sci(x: float) -> str:
    return f"{x:.2e}".replace(".", ",")


def report(res: dict, treino: dict) -> str:
    rows = res["linhas"]
    ok = [r for r in rows if r["resiste"]]
    top = [r for r in rows if "z_top6" in r]
    w = res["white"]
    L = ["# Houve aprendizado? (exploratório)", "",
         f"Gerado por `python -m megalearn.avaliacao` em {datetime.now():%d/%m/%Y %H:%M}, a partir de "
         f"`reports/treino.json` (treino de {treino['meta']['quando']}). Concursos reais 1–{treino['meta']['draws']}; "
         "o modelo só pontua concursos que ainda não viu (walk-forward).", "",
         "## Resposta curta", "",
         f"- **Estatisticamente:** {len(ok)} de {res['testes']} combinações modelo × recorte superam os históricos "
         f"justos depois da correção de Holm (α = {fmt(res['alpha'], 2)}). "
         + ("O modelo aprendeu algo real sobre o passado: as frequências das dezenas não foram uniformes."
            if ok else "Nenhuma resiste: não há evidência de aprendizado."),
         (f"- **Reality check de White:** o melhor teste ({w['melhor']['modelo']}, "
          f"{SEG_LABEL[w['melhor']['recorte']]}) contra o máximo dos {w['testes']} testes em cada um dos "
          f"{w['historicos']} históricos justos dá p = {fmt(w['p'])}; no passo a passo de Romano e Wolf, "
          f"{w['resistem']} de {w['testes']} resistem."
          if w else "- **Reality check de White:** sem as pontuações por histórico de S0 "
          "(`data/cache/nulo_s0.json` ausente ou de outra rodada): rode `make treinar`."),
         f"- **Na prática:** as 6 dezenas mais prováveis acertaram de {fmt(min(r['acertos_top6'] for r in top))} "
         f"a {fmt(max(r['acertos_top6'] for r in top))} por concurso, contra {fmt(TOP6_MEAN, 1)} do acaso "
         f"(z de {fmt(min(r['z_top6'] for r in top), 2)} a {fmt(max(r['z_top6'] for r in top), 2)}). "
         "O ganho aparece no meio do ranking, não no topo, onde uma aposta seria decidida.",
         ic_summary(rows), "",
         "## Por modelo e recorte", "",
         "ΔLL por célula (positivo = melhor que o nulo de 10%); nats no recorte = ΔLL × células. "
         f"Posição média das sorteadas: acaso = {fmt(RANK_MEAN, 1)}, negativo no z = melhor. "
         f"p contra S0; p Holm sobre os {res['testes']} testes.", "",
         "| Modelo | Recorte | Concursos | ΔLL | IC 95% do ΔLL (bootstrap) | Nats no recorte | p | p Holm | t (vs S0) | p White passo a passo | "
         "Resiste? (Holm / White) | Posição média | z posição | Acertos top-6 | z top-6 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        p = fmt(r["p"]) + ("*" if r["no_piso"] else "")
        L.append(f"| {r['modelo']} | {SEG_LABEL[r['recorte']]} | {r['concursos']} | {sci(r['delta_ll'])} | "
                 f"{(sci(r['ic95'][0]) + ' a ' + sci(r['ic95'][1]) + (' (contém 0)' if r['ic95'][0] <= 0 else '')) if 'ic95' in r else '–'} | "
                 f"{fmt(r['nats_total'], 2)} | {p} | {fmt(r['p_holm'])} | "
                 f"{fmt(r['t'], 2) if 't' in r else '–'} | {fmt(r['p_stepm']) if 'p_stepm' in r else '–'} | "
                 f"{'sim' if r['resiste'] else 'não'} / "
                 f"{('sim' if r['resiste_stepm'] else 'não') if 'resiste_stepm' in r else '–'} | "
                 f"{fmt(r['posicao_media'], 2)} | {fmt(r['z_posicao'], 2)} | "
                 f"{fmt(r['acertos_top6']) if 'acertos_top6' in r else '–'} | "
                 f"{fmt(r['z_top6'], 2) if 'z_top6' in r else '–'} |")
    L += ["", f"\\* p no piso da simulação: com {round(1 / res['piso_p']) - 1} históricos justos, o menor p possível é "
          f"{fmt(res['piso_p'], 4)}. O valor real pode ser menor; o Holm sobre o piso é conservador.", "",
          "Na Mega da Virada (18 concursos) o z da posição usa aproximação normal: leia só como ilustração.", "",
          (f"IC 95% do ΔLL: bootstrap sobre concursos ({res['bootstrap']['b']} reamostras, seed "
           f"{res['bootstrap']['seed']}, percentis 2,5 e 97,5). Mede o tamanho do efeito de cada linha isolada; "
           "não corrige a escolha do melhor entre os testes (para isso, Holm e White). Na Virada, com 18 "
           "concursos, o IC é só ilustrativo."
           if res.get("bootstrap") else "IC 95% do ΔLL: não calculado (binário Go indisponível)."), "",
          "Posição média e AUC são a mesma informação: num concurso, AUC = (345 − 6 × posição média) / 324 "
          "(posição 30,5 → AUC 0,5; 25,5 → 0,59).", "",
          "## As duas correções conjuntas", "",
          "- **Holm (1979):** ordena os p-valores e exige do k-ésimo menor p < α/(m−k+1). Vale para "
          "qualquer dependência entre os testes, mas não a aproveita: aqui os testes são muito "
          "correlacionados (mesmos concursos, modelos parecidos), então é conservadora.",
          "- **Reality check de White (2000)**, passo a passo de Romano e Wolf (2005): t = ΔLL padronizado "
          "pela média e desvio em S0. A pergunta \"o melhor de todos os testes supera o acaso?\" é "
          "respondida comparando o maior t real com o maior t de cada histórico justo, que passou pelos "
          "mesmos modelos e recortes; a correlação entre os testes entra sozinha. O passo a passo retira os "
          "testes já rejeitados e repete, dando um p ajustado por teste. A padronização segue a versão "
          "studentizada de Hansen (2005), para a Virada (18 concursos, ΔLL muito variável) não dominar o máximo.",
          "- O piso do p é o mesmo nas duas: 1/(históricos justos + 1).", "",
          "## Por que isto ainda não é aprendizado comprovado", "",
          "1. **Mesmos dados da hipótese.** A anomalia da dezena 10 foi vista neste histórico. Isto é a versão "
          "fora da amostra do qui-quadrado do explorer, não evidência independente.",
          "2. **Correlação entre testes.** Os modelos e os recortes compartilham dados; Holm é válido sob "
          "qualquer dependência, mas conservador. O *reality check* de White (2000) usaria essa dependência.",
          "3. **Retreinar não muda nada.** Seeds fixas e dados até o concurso 3091: o resultado é determinístico. "
          "Evidência nova só vem de concursos novos: teste confirmatório pré-registrado (HL1, concursos 3092–3541) "
          "e palpites registrados em `registro/palpites.jsonl`.", ""]
    return "\n".join(L)


def write(treino: dict, null: dict | None = None) -> dict:
    """Avalia, grava reports/avaliacao.md e .json e devolve o resultado."""
    try:
        pd = real_per_draw(treino)
    except (FileNotFoundError, RuntimeError) as e:  # sem o binário Go: relatório sem o IC
        print(f"aviso: IC do ΔLL não calculado ({e})")
        pd = None
    res = evaluate(treino, null if null is not None else load_null(), pd)
    REPORT_MD.write_text(report(res, treino))
    REPORT_JSON.write_text(json.dumps({"origem": "reports/treino.json", "treino_quando": treino["meta"]["quando"],
                                       **res}, ensure_ascii=False, indent=1))
    return res


def main(argv=None) -> int:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    write(json.loads(TREINO_JSON.read_text()))
    print(f"{REPORT_MD.relative_to(data.ROOT)} e {REPORT_JSON.name} gravados")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
