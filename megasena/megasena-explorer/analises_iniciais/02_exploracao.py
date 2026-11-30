"""Etapa 2 - exploração descritiva: observado vs teórico."""
import json
from math import comb
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy import stats

df = pd.read_csv("megasena_limpo.csv", parse_dates=["data"])
D = df[[f"d{i}" for i in range(1, 7)]].to_numpy()
N = len(D)
T = comb(60, 6)
out = {"N": N}

# 1. Frequência de cada dezena
freq = np.bincount(D.ravel(), minlength=61)[1:]
esp = N * 6 / 60
chi2, p = stats.chisquare(freq)
order = np.argsort(freq)
out["freq"] = {"esperado": esp, "min": [int(order[0] + 1), int(freq.min())],
               "max": [int(order[-1] + 1), int(freq.max())], "chi2": chi2, "p": p,
               "top5": [(int(i + 1), int(freq[i])) for i in order[::-1][:5]],
               "bottom5": [(int(i + 1), int(freq[i])) for i in order[:5]]}
# amplitude min-max esperada sob acaso (simulação)
rng = np.random.default_rng(42)
amp = []
for _ in range(2000):
    sim = np.argsort(rng.random((N, 60)), axis=1)[:, :6]
    f = np.bincount(sim.ravel(), minlength=60)
    amp.append(f.max() - f.min())
amp = np.array(amp)
out["freq"]["amplitude_obs"] = int(freq.max() - freq.min())
out["freq"]["amplitude_sim_p5_p50_p95"] = np.percentile(amp, [5, 50, 95]).tolist()
out["freq"]["pct_sim_amp_maior_ou_igual"] = float((amp >= freq.max() - freq.min()).mean())

# 2. Ímpares
imp = (D % 2).sum(1)
obs = np.bincount(imp, minlength=7)
teo = np.array([comb(30, k) * comb(30, 6 - k) / T for k in range(7)])
out["impares"] = {"obs_pct": (obs / N).tolist(), "teo_pct": teo.tolist(),
                  "p": stats.chisquare(obs, teo * N).pvalue}

# 3. Baixos (1-30) — mesma distribuição teórica
bx = (D <= 30).sum(1)
obs_b = np.bincount(bx, minlength=7)
out["baixos"] = {"obs_pct": (obs_b / N).tolist(), "p": stats.chisquare(obs_b, teo * N).pvalue}

# 4. Soma
dp = [defaultdict(int) for _ in range(7)]
dp[0][0] = 1
for n in range(1, 61):
    for k in range(6, 0, -1):
        for s, c in list(dp[k - 1].items()):
            dp[k][s + n] += c
somas_teo = dp[6]
s_obs = D.sum(1)
faixas = [(21, 115), (116, 149), (150, 183), (184, 216), (217, 250), (251, 345)]
fx = []
for a, b in faixas:
    t = sum(c for s, c in somas_teo.items() if a <= s <= b) / T
    o = float(((s_obs >= a) & (s_obs <= b)).mean())
    fx.append({"faixa": f"{a}-{b}", "teo": t, "obs": o})
out["soma"] = {"media_obs": float(s_obs.mean()), "dp_obs": float(s_obs.std()),
               "media_teo": 183.0, "dp_teo": 40.583, "faixas": fx,
               "min": int(s_obs.min()), "max": int(s_obs.max())}
# KS discreto aproximado via comparação de CDF
cdf_teo = np.cumsum([somas_teo.get(s, 0) for s in range(21, 346)]) / T
cdf_obs = np.array([(s_obs <= s).mean() for s in range(21, 346)])
out["soma"]["ks_dist"] = float(np.abs(cdf_obs - cdf_teo).max())
out["soma"]["ks_crit_5pct"] = 1.36 / np.sqrt(N)

# 5. Consecutivos
cons = (np.diff(D, axis=1) == 1).any(1)
out["consecutivos"] = {"obs": float(cons.mean()), "teo": 1 - comb(55, 6) / T,
                       "p": stats.binomtest(int(cons.sum()), N, 1 - comb(55, 6) / T).pvalue}

# 6. Repetição do concurso anterior
rep = np.array([len(set(D[i]) & set(D[i - 1])) for i in range(1, N)])
teo_rep = [comb(6, k) * comb(54, 6 - k) / T for k in range(7)]
obs_rep = np.bincount(rep, minlength=7)
out["repeticao"] = {"obs_pct": (obs_rep / (N - 1)).tolist(), "teo_pct": teo_rep,
                    "p": stats.chisquare(obs_rep[:3].tolist() + [obs_rep[3:].sum()],
                                         (np.array(teo_rep[:3] + [sum(teo_rep[3:])]) * (N - 1))).pvalue}

# 7. Atrasos (intervalo entre aparições) — teoria geométrica p = 0.1
gaps = []
atraso_atual = {}
for n in range(1, 61):
    idx = np.where((D == n).any(1))[0]
    gaps.extend(np.diff(idx).tolist())
    atraso_atual[n] = int(N - 1 - idx[-1])
gaps = np.array(gaps)
out["atrasos"] = {"media_obs": float(gaps.mean()), "media_teo": 10.0,
                  "max_obs": int(gaps.max()),
                  "pct_ge_30_obs": float((gaps >= 30).mean()), "pct_ge_30_teo": 0.9 ** 29,
                  "pct_1_obs": float((gaps == 1).mean()), "pct_1_teo": 0.1,
                  "mais_atrasados_hoje": sorted(atraso_atual.items(), key=lambda x: -x[1])[:5]}

json.dump(out, open("resultados_etapa2.json", "w"), indent=1, default=float)
pd.DataFrame({"dezena": range(1, 61), "frequencia": freq,
              "atraso_atual": [atraso_atual[n] for n in range(1, 61)]}).to_csv("frequencias.csv", index=False)
print(json.dumps(out, indent=1, default=float))
