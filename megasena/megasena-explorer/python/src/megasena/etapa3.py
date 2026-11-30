"""Executa todas as análises da etapa 3 com os parâmetros pré-registrados.

Uso: ``python -m megasena.etapa3`` grava ``reports/etapa3_resultados.json``,
as tabelas CSV em ``reports/etapa3/`` e imprime um resumo. O relatório em
Markdown é gerado por ``megasena.report_etapa3`` a partir desses arquivos.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from . import bayes, forecast, io, power
from . import randomness as rd
from .descriptive import frequencies

OUT_DIR = io.ROOT / "reports" / "etapa3"
RESULTS_JSON = io.ROOT / "reports" / "etapa3_resultados.json"
SPLIT = 1545  # concursos 1..1545 | 1546..3091
POWER_GRID = [150, 300, 450, 600, 900, 1200, 1500]
# Concursos > 3091 pertencem ao teste prospectivo de H1 (3092–3541, ver
# reports/hipoteses.md) e NÃO podem entrar em nenhuma análise da etapa 3.
LAST_SEEN = 3091


def _periods(d):
    return {"total": (d, 1), "1-1545": (d[:SPLIT], 1), "1546-3091": (d[SPLIT:], SPLIT + 1)}


def run() -> dict:
    t0 = time.time()
    df = io.load_clean()
    df = df[df["Concurso"] <= LAST_SEEN].reset_index(drop=True)
    d = io.draws(df)
    n = len(d)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res: dict = {"n": n, "ultimo_concurso": int(df["Concurso"].iloc[-1])}

    # 1. por dezena -------------------------------------------------------
    res["por_dezena"] = {}
    for name, (part, _) in _periods(d).items():
        t = rd.per_ball_table(part)
        t.to_csv(OUT_DIR / f"por_dezena_{name}.csv", index=False)
        sig = t[t.q_bh < 0.05]
        res["por_dezena"][name] = {
            "n": len(part),
            "bonferroni_signif": t.loc[t.p_bonf < 0.05, "dezena"].tolist(),
            "bh_signif": sig["dezena"].tolist(),
            "extremos": t.loc[t.z.abs().nlargest(4).index,
                              ["dezena", "count", "p_hat", "ci_lo", "ci_hi", "z", "p", "p_bonf", "q_bh"]
                              ].to_dict("records"),
        }

    # 2. ponto de mudança ---------------------------------------------------
    cp = rd.changepoint_per_ball(d, perms=2000, seed=301)
    cp.table.to_csv(OUT_DIR / "ponto_mudanca_por_dezena.csv", index=False)
    np.save(OUT_DIR / "cusum_paths.npy", cp.paths[:, [9, 25]])
    top = cp.table.nsmallest(5, "p_perm")
    res["ponto_mudanca_dezena"] = {
        "bh_signif": cp.table.loc[cp.table.q_bh < 0.05, "dezena"].tolist(),
        "menores_p": top.to_dict("records"),
        "dezenas_10_26": cp.table.iloc[[9, 25]].to_dict("records"),
    }
    mv = rd.changepoint_multivariate(d, perms=1000, seed=302)
    np.save(OUT_DIR / "multivariado_perfil.npy", np.c_[mv.profile_t, mv.profile])
    res["ponto_mudanca_multi"] = {
        "stat": mv.stat, "t_hat": mv.t_hat, "concurso_mudanca": mv.concurso_mudanca,
        "data_mudanca": str(df["data"].iloc[mv.t_hat].date()), "p_perm": mv.p_perm,
        "perto_de_1546": bool(1446 <= mv.concurso_mudanca <= 1646),
    }

    # 3. walk-forward -------------------------------------------------------
    res["walk_forward"] = {}
    for label, kw in {"movel_500": {}, "expansivel": {"expanding": True}}.items():
        wf = forecast.walk_forward(d, **kw)
        null = forecast.null_deltas(n, 1000, seed=303, **kw)
        dll, dbs = wf.delta_log_loss, wf.delta_brier
        entry = {
            "celulas": int(wf.obs.size), "concursos_teste": int(len(wf.obs)),
            "log_loss_modelo": wf.log_loss(wf.pred), "log_loss_nulo": wf.log_loss(0.1),
            "brier_modelo": wf.brier(wf.pred), "brier_nulo": wf.brier(0.1),
            "delta_log_loss": dll, "delta_brier": dbs,
            "p_log_loss": float(((null[:, 0] >= dll).sum() + 1) / 1001),
            "p_brier": float(((null[:, 1] >= dbs).sum() + 1) / 1001),
            "null_dll_p50_p95": np.percentile(null[:, 0], [50, 95]).tolist(),
            "pred_min_max": [float(wf.pred.min()), float(wf.pred.max())],
        }
        if label == "movel_500":
            np.save(OUT_DIR / "calibracao.npy", forecast.calibration(wf))
            entry["confusao"] = [forecast.confusion(wf, th) for th in (0.5, 0.11)]
        else:
            # EXPLORATÓRIO (não pré-registrado): de onde vem o ganho
            x, p = wf.obs, wf.pred
            gain = -(x * np.log(0.1) + (1 - x) * np.log(0.9)) + (x * np.log(p) + (1 - x) * np.log(1 - p))
            by_ball = gain.sum(axis=0)
            concurso = np.arange(len(x)) + wf.test_start + 1
            order = np.argsort(-by_ball)
            entry["decomposicao_exploratoria"] = {
                "ganho_total_nats": float(by_ball.sum()),
                "top_dezenas": [(int(i + 1), float(by_ball[i])) for i in order[:4]],
                "ganho_sem_10_26": float(by_ball.sum() - by_ball[9] - by_ball[25]),
                "ganho_testes_ate_1545": float(gain[concurso <= SPLIT].sum()),
                "ganho_testes_desde_1546": float(gain[concurso > SPLIT].sum()),
            }
        res["walk_forward"][label] = entry

    # 4. bayes ------------------------------------------------------------
    res["bayes"] = {}
    for name, (part, _) in _periods(d).items():
        fit = bayes.fit(part)
        pm = fit.posterior_mean()
        res["bayes"][name] = {
            "phat_10": float(fit.counts[9] / fit.n),
            "tau": fit.tau, "kappa": None if np.isinf(fit.kappa) else fit.kappa,
            "pm_10": pm[9], "pm_26": pm[25], "pm_min_max": [pm.min(), pm.max()],
            "P_p10_maior_0.1": fit.prob_above(10), "P_p26_maior_0.1": fit.prob_above(26),
        }

    # 5. pares e trincas ----------------------------------------------------
    pr = rd.pairs_test(d, reps=1000, seed=304)
    pr.table.to_csv(OUT_DIR / "pares.csv", index=False)
    # EXPLORATÓRIO (não pré-registrado): mesmo qui² de pares, condicionado às
    # frequências observadas de cada dezena (cadeia de trocas que as fixa).
    e_pair = n * rd.P_PAIR
    null_cond = np.array([((rd.pair_counts(s) - e_pair) ** 2 / e_pair).sum()
                          for s in rd.swap_chain(d, samples=400, thin=20_000, seed=306)])
    p_cond = float(((null_cond >= pr.chi2).sum() + 1) / (len(null_cond) + 1))
    res["pares"] = {
        "esperado": float(n * rd.P_PAIR),
        "bh_signif": pr.table.loc[pr.table.q_bh < 0.05, ["a", "b", "count"]].to_dict("records"),
        "bonf_signif": int((pr.table.p_bonf < 0.05).sum()),
        "menores_p": pr.table.nsmallest(5, "p")[["a", "b", "count", "expected", "expected_cond", "p", "q_bh"]
                                               ].to_dict("records"),
        "chi2": pr.chi2, "chi2_p": pr.chi2_p,
        "chi2_null_p50_p95": np.percentile(pr.null_chi2, [50, 95]).tolist(),
        "exploratorio_chi2_p_dado_marginais": p_cond,
        "exploratorio_null_cond_p50_p95": np.percentile(null_cond, [50, 95]).tolist(),
        "trinca_max": pr.triple_max, "trinca_max_p": pr.triple_max_p,
        "trinca_max_null_dist": {int(k): int(v) for k, v in
                                 zip(*np.unique(pr.null_triple_max, return_counts=True))},
    }

    # 6. dependência serial -------------------------------------------------
    ov = rd.overlap_by_lag(d)
    ov.to_csv(OUT_DIR / "sobreposicao_lags.csv", index=False)
    runs = rd.runs_per_ball(d)
    runs.to_csv(OUT_DIR / "runs_por_dezena.csv", index=False)
    res["serial"] = {
        "overlap": ov.to_dict("records"),
        "runs_bh_signif": runs.loc[runs.q_bh < 0.05, "dezena"].tolist(),
        "runs_menores_p": runs.nsmallest(3, "p").to_dict("records"),
    }

    # 7. poder ----------------------------------------------------------------
    single = []
    for p1 in (0.12, 0.13):
        for label, alpha in (("0,05", 0.05), ("0,05/60", 0.05 / 60)):
            nn = power.n_single_ball(p1, alpha=alpha)
            single.append({"p1": p1, "alpha": label, "n_normal": nn,
                           "poder_exato_em_n_normal": power.exact_power_single(nn, p1, alpha),
                           "n_exato": power.n_single_ball_exact(p1, alpha=alpha)})
    a = d[SPLIT:]
    fa = frequencies(a)
    dev_a = fa - 0.1 * len(a)
    target = bayes.fit(a).posterior_mean()
    log_w = power.calibrate_weights(target, seed=305)
    rng = np.random.default_rng(305)
    curve = [{"M": m, "poder": power.power_s_test(dev_a, log_w, m, 2000, rng)} for m in POWER_GRID]
    chosen = next((c["M"] for c in curve if c["poder"] >= 0.8), POWER_GRID[-1])
    per_year = int(((df["data"].dt.year == 2025)).sum())
    res["poder"] = {"uma_dezena": single, "teste_S": curve, "M_escolhido": chosen,
                    "sorteios_2025": per_year, "anos_aprox": chosen / per_year,
                    "cenario_tau": bayes.fit(a).tau,
                    "cenario_p_min_max": [float(target.min()), float(target.max())]}

    res["segundos"] = round(time.time() - t0, 1)
    RESULTS_JSON.write_text(json.dumps(res, indent=1, default=_json_default, ensure_ascii=False))
    return res


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


if __name__ == "__main__":
    r = run()
    print(json.dumps(r, indent=1, default=_json_default, ensure_ascii=False))
