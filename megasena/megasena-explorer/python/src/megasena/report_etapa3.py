"""Gera `reports/etapa3.md` e os gráficos a partir das saídas de `megasena.etapa3`.

Uso: ``python -m megasena.report_etapa3`` (rode antes ``python -m megasena.etapa3``).
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import forecast, io
from .etapa3 import OUT_DIR, RESULTS_JSON, SPLIT

REPORT = io.ROOT / "reports" / "etapa3.md"
FIG_DIR = io.ROOT / "reports" / "figuras"

# paleta de referência (validada): duas séries = azul + laranja
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE = "#2a78d6", "#eb6834"


def _style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
        "axes.titlesize": 10, "axes.titleweight": "bold", "lines.linewidth": 2,
    })


def fmt(x, nd=3):
    """Número no formato brasileiro."""
    if isinstance(x, (int, np.integer)):
        return f"{x:,}".replace(",", ".")
    s = f"{x:,.{nd}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def fp(p):
    """p-valor legível."""
    if p < 0.001:
        return f"{p:.1e}".replace(".", ",")
    return fmt(p, 3)


def fsci(x):
    """Notação científica com vírgula decimal."""
    return f"{x:.1e}".replace(".", ",")


def pct(x, nd=1):
    return fmt(100 * x, nd) + "%"


# ------------------------------------------------------------------ gráficos


def fig_per_ball():
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True)
    for ax, name in zip(axes, ["1-1545", "1546-3091"]):
        t = pd.read_csv(OUT_DIR / f"por_dezena_{name}.csv")
        ax.vlines(t.dezena, t.ci_lo * 100, t.ci_hi * 100, color=BLUE, linewidth=1.2, alpha=0.55)
        ax.scatter(t.dezena, t.p_hat * 100, s=18, color=BLUE, zorder=3,
                   edgecolor=SURFACE, linewidth=1)
        sig = t[t.p_bonf < 0.05]
        ax.scatter(sig.dezena, sig.p_hat * 100, s=34, color=ORANGE, zorder=4,
                   edgecolor=SURFACE, linewidth=1.5)
        ax.axhline(10, color=INK2, linewidth=1, linestyle="--")
        for b in (10, 26):
            r = t.iloc[b - 1]
            ax.annotate(str(b), (b, r.ci_hi * 100), xytext=(0, 3), textcoords="offset points",
                        ha="center", fontsize=8, color=INK)
        ax.set_title(f"Concursos {name.replace('-', '–')}", loc="left")
        ax.set_ylabel("% dos concursos")
        ax.set_ylim(6, 16)
    axes[-1].set_xlabel("dezena")
    axes[-1].set_xticks([1, 10, 20, 26, 30, 40, 50, 60])
    fig.text(0.01, 0.005, "Pontos: p̂ com IC de Wilson 95%. Laranja: significativo após Bonferroni (60 testes). "
             "Tracejado: 10% teórico.", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIG_DIR / "etapa3_por_dezena.png", dpi=150)
    plt.close(fig)


def fig_changepoint(res):
    paths = np.load(OUT_DIR / "cusum_paths.npy")
    prof = np.load(OUT_DIR / "multivariado_perfil.npy")
    t = np.arange(1, len(paths) + 1) + 1  # concurso seguinte ao corte
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True)
    for col, b, color in ((0, 10, BLUE), (1, 26, ORANGE)):
        a1.plot(t, paths[:, col], color=color, label=f"dezena {b}")
    a1.axhline(0, color=INK2, linewidth=0.8)
    a1.set_ylabel("aparições − esperado acumulado")
    a1.set_title("CUSUM por dezena (desvio acumulado em relação à média do período)", loc="left")
    a1.legend(frameon=False, loc="upper left")
    a2.plot(prof[:, 0] + 1, prof[:, 1], color=BLUE)
    a2.set_ylabel("Tₜ (60 dezenas)")
    a2.set_title("Estatística multivariada de mudança Tₜ", loc="left")
    a2.set_xlabel("concurso")
    mv = res["ponto_mudanca_multi"]
    for ax in (a1, a2):
        ax.axvline(SPLIT + 1, color=INK2, linestyle="--", linewidth=1)
        ax.axvline(mv["concurso_mudanca"], color=INK2, linestyle=":", linewidth=1)
    a2.annotate("1546 (corte post hoc)", (SPLIT + 1, a2.get_ylim()[1]), xytext=(-4, -10),
                textcoords="offset points", ha="right", fontsize=7.5, color=INK2)
    a2.annotate(f"t̂ = {mv['concurso_mudanca']}", (mv["concurso_mudanca"], a2.get_ylim()[1]),
                xytext=(4, -10), textcoords="offset points", fontsize=7.5, color=INK2)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "etapa3_ponto_mudanca.png", dpi=150)
    plt.close(fig)


def fig_power(res):
    c = pd.DataFrame(res["poder"]["teste_S"])
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.plot(c.M, c.poder * 100, color=BLUE, marker="o", markersize=5,
            markeredgecolor=SURFACE, markeredgewidth=1.5)
    ax.axhline(80, color=INK2, linestyle="--", linewidth=1)
    m = res["poder"]["M_escolhido"]
    ax.annotate(f"M = {m}", (m, c.set_index("M").poder[m] * 100), xytext=(8, -12),
                textcoords="offset points", fontsize=8)
    ax.set_xlabel("concursos futuros (M)")
    ax.set_ylabel("poder (%)")
    ax.set_ylim(0, 102)
    ax.set_title("Poder do teste prospectivo S se H1 for verdadeira", loc="left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "etapa3_poder.png", dpi=150)
    plt.close(fig)


def fig_calibration():
    cal = np.load(OUT_DIR / "calibracao.npy")
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    lo, hi = 0.085, 0.118
    ax.plot([lo * 100, hi * 100], [lo * 100, hi * 100], color=INK2, linestyle="--", linewidth=1)
    ax.plot(cal[:, 0] * 100, cal[:, 1] * 100, color=BLUE, marker="o", markersize=5,
            markeredgecolor=SURFACE, markeredgewidth=1.5)
    ax.set_xlim(lo * 100, hi * 100); ax.set_ylim(lo * 100, hi * 100)
    ax.set_xlabel("probabilidade prevista (%)")
    ax.set_ylabel("frequência observada (%)")
    ax.set_title("Calibração (janela móvel, decis)", loc="left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "etapa3_calibracao.png", dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ texto


def render(res) -> str:
    pb = res["por_dezena"]
    cpd = res["ponto_mudanca_dezena"]
    mv = res["ponto_mudanca_multi"]
    wfm, wfe = res["walk_forward"]["movel_500"], res["walk_forward"]["expansivel"]
    by = res["bayes"]
    pr = res["pares"]
    se = res["serial"]
    po = res["poder"]
    t_tot = pd.read_csv(OUT_DIR / "por_dezena_total.csv")
    t_rec = pd.read_csv(OUT_DIR / "por_dezena_1546-3091.csv")
    cpt = pd.read_csv(OUT_DIR / "ponto_mudanca_por_dezena.csv")

    def ball_row(t, b):
        r = t.iloc[b - 1]
        return (f"| {b} | {int(r['count'])} | {pct(r.p_hat, 2)} | {pct(r.ci_lo, 2)}–{pct(r.ci_hi, 2)} "
                f"| {fmt(r.z, 2)} | {fp(r.p)} | {fp(r.p_bonf)} | {fp(r.q_bh)} |")

    L = []
    w = L.append
    w("# Etapa 3 — testes de aleatoriedade\n")
    w(f"Dados: concursos 1 a {res['ultimo_concurso']} ({fmt(res['n'])} sorteios). "
      "Parâmetros, seeds e critérios pré-registrados em `reports/hipoteses.md` (2026-11-27) "
      "antes da execução. Gerado por `python -m megasena.etapa3` e "
      "`python -m megasena.report_etapa3`; nenhum número foi digitado à mão.\n")
    w("**Status dos resultados.** Nada aqui é confirmatório para H1: todos os testes usam os "
      "mesmos concursos em que H1 foi formulada, e servem para medir consistência. "
      "Os testes de H2 (pares) e H3 (dependência serial) são confirmatórios, porque "
      "essas análises não tinham sido feitas antes (exceto a repetição com o concurso "
      "anterior). A única confirmação possível de H1 é o teste prospectivo nos concursos "
      f"3092 a {3091 + po['M_escolhido']}.\n")

    w("## Resumo\n")
    w(f"- **Dezena 26** ({pct(t_tot.iloc[25].p_hat, 2)} contra 10%) é a única significativa "
      f"no histórico inteiro após Bonferroni (p ajustado {fp(t_tot.iloc[25].p_bonf)}). "
      f"A **dezena 10** passa só por BH (q = {fp(t_tot.iloc[9].q_bh)}); com o teste binomial "
      f"exato ela **não** passa por Bonferroni (p ajustado {fp(t_tot.iloc[9].p_bonf)}), ao "
      "contrário do z normal da etapa 2. Em 1546–3091 a 10 tem "
      f"z = {fmt(t_rec.iloc[9].z, 2)} (Bonferroni {fp(t_rec.iloc[9].p_bonf)}).")
    w(f"- **Ponto de mudança:** nenhuma dezena tem mudança significativa após BH "
      f"(menor q = {fp(cpt.q_bh.min())}). O teste multivariado dá p = {fp(mv['p_perm'])} "
      f"com t̂ no concurso **{mv['concurso_mudanca']}** ({mv['data_mudanca']}), "
      f"{'perto' if mv['perto_de_1546'] else 'longe'} de 1546. A mudança estimada para a "
      f"dezena 10 é no concurso {cpd['dezenas_10_26'][0]['concurso_mudanca']}, e a 26 "
      "não tem mudança (fica abaixo da média o tempo todo).")
    w(f"- **Walk-forward:** com janela móvel de 500 o modelo não ganha do nulo "
      f"(p = {fp(wfm['p_log_loss'])}). Com janela expansível ganha por uma margem "
      f"minúscula mas acima do acaso (Δlog-loss = {fsci(wfe['delta_log_loss'])} nats por "
      f"célula, p = {fp(wfe['p_log_loss'])}). A decomposição exploratória mostra que o ganho vem "
      "inteiro das dezenas 26 e 10 e dos testes após 1546.")
    w(f"- **Pares (H2):** o teste global pré-registrado rejeita no limite (p = {fp(pr['chi2_p'])}), "
      "mas nenhum par individual é significativo (BH ou Bonferroni). Descontando as "
      "frequências das dezenas (exploratório), p = "
      f"{fp(pr['exploratorio_chi2_p_dado_marginais'])}. "
      f"Trincas: máximo {pr['trinca_max']}, p = {fp(pr['trinca_max_p'])}.")
    ov1 = se["overlap"][0]
    w(f"- **Dependência serial (H3):** nenhuma defasagem de 1 a 10 se afasta de 0,6 após "
      f"Bonferroni (defasagem 1: média {fmt(ov1['mean'])}, p = {fp(ov1['p'])}). "
      f"Teste de sequências: nenhuma dezena após BH. **H3 não rejeitada.**")
    w(f"- **Poder:** o teste prospectivo S atinge 80% com **M = {po['M_escolhido']}** "
      f"concursos (≈ {fmt(po['anos_aprox'], 1)} anos ao ritmo de 2025), *se* o viés for do "
      f"tamanho estimado (τ = {fmt(po['cenario_tau'], 4)}). Para uma dezena isolada, "
      "10% → 13% exige "
      f"{fmt(next(s['n_exato'] for s in po['uma_dezena'] if s['p1'] == 0.13 and s['alpha'] != '0,05'))} "
      "concursos com Bonferroni.\n")

    w("## 1. Frequência por dezena\n")
    w("Teste binomial exato bilateral, IC de Wilson, Bonferroni e BH sobre as 60 dezenas.\n")
    w("![p̂ por dezena](figuras/etapa3_por_dezena.png)\n")
    for name, t in (("Total", t_tot), ("1546–3091", t_rec),
                    ("1–1545", pd.read_csv(OUT_DIR / "por_dezena_1-1545.csv"))):
        key = {"Total": "total", "1546–3091": "1546-3091", "1–1545": "1-1545"}[name]
        info = pb[key]
        w(f"**{name}** (n = {fmt(info['n'])}): Bonferroni {info['bonferroni_signif'] or 'nenhuma'}, "
          f"BH {info['bh_signif'] or 'nenhuma'}.\n")
        w("| Dezena | Saídas | p̂ | IC 95% | z | p | Bonferroni | BH |")
        w("|---|---|---|---|---|---|---|---|")
        for e in info["extremos"]:
            w(ball_row(t, e["dezena"]))
        w("")
    w("Observação: na etapa 2 a dezena 10 passava de Bonferroni pelo z normal "
      "(3,35 > 3,34). Com o teste exato o p é "
      f"{fp(t_tot.iloc[9].p)}, acima de 0,05/60 = 0,00083. É um caso de fronteira, "
      "e a conclusão não deve depender dele.\n")

    w("## 2. Ponto de mudança\n")
    w("Numa série 0/1 a estatística de Pettitt é exatamente n·(CUSUM), então os dois testes "
      "são o mesmo (identidade verificada em `tests/test_etapa3_methods.py`). p-valores por "
      "2.000 permutações da ordem dos concursos, BH sobre 60.\n")
    w("![ponto de mudança](figuras/etapa3_ponto_mudanca.png)\n")
    w("| Dezena | Mudança estimada (concurso) | K | p permutação | p Kolmogorov | BH |")
    w("|---|---|---|---|---|---|")
    for e in cpd["menores_p"]:
        w(f"| {e['dezena']} | {e['concurso_mudanca']} | {fmt(e['K'], 1)} | {fp(e['p_perm'])} "
          f"| {fp(e['p_kolmogorov'])} | {fp(e['q_bh'])} |")
    e26 = cpd["dezenas_10_26"][1]
    w(f"| 26 | {e26['concurso_mudanca']} | {fmt(e26['K'], 1)} | {fp(e26['p_perm'])} "
      f"| {fp(e26['p_kolmogorov'])} | {fp(e26['q_bh'])} |\n")
    w(f"**Multivariado** (60 dezenas juntas): M = {fmt(mv['stat'], 1)}, p = {fp(mv['p_perm'])} "
      f"(1.000 permutações), t̂ = concurso {mv['concurso_mudanca']} ({mv['data_mudanca']}). "
      f"O critério pré-registrado \"perto de 1546\" (1446–1646) **não** foi atendido.\n")
    c10 = cpd["dezenas_10_26"][0]["concurso_mudanca"]
    df = io.load_clean().set_index("Concurso")
    w(f"Leitura: a 26 é baixa de forma estável desde o início (p = {fp(e26['p_perm'])} para "
      "mudança), o que não combina com um ponto de mudança. O desvio da 10 começa antes de "
      f"2013 (estimativa no concurso {c10}, {df.loc[c10, 'data'].date()}). Se existe um regime "
      f"diferente, o teste multivariado o coloca em {mv['data_mudanca'][:4]}, e mesmo isso está "
      "no limite de 5%, sem correção para as várias análises de sensibilidade desta etapa.\n")

    w("## 3. Validação walk-forward\n")
    w("Modelo beta-binomial com shrinkage estimado na janela de treino; pontuação nas 60 "
      "indicadoras de cada concurso de teste; p unilateral contra 1.000 históricos uniformes "
      "simulados submetidos ao mesmo procedimento.\n")
    w("| Janela | Log-loss modelo | Log-loss nulo | Δ por célula | p | Brier modelo | Brier nulo | p |")
    w("|---|---|---|---|---|---|---|---|")
    for label, e in (("Móvel 500", wfm), ("Expansível", wfe)):
        w(f"| {label} | {fmt(e['log_loss_modelo'], 6)} | {fmt(e['log_loss_nulo'], 6)} | "
          f"{fsci(e['delta_log_loss'])} | {fp(e['p_log_loss'])} | {fmt(e['brier_modelo'], 6)} | "
          f"{fmt(e['brier_nulo'], 6)} | {fp(e['p_brier'])} |")
    w("")
    w(f"As probabilidades previstas ficam entre {pct(wfm['pred_min_max'][0])} e "
      f"{pct(wfm['pred_min_max'][1])} (janela móvel): o shrinkage mantém o modelo perto do nulo.\n")
    dx = wfe["decomposicao_exploratoria"]
    tops = ", ".join(f"{b} ({fmt(g, 2)})" for b, g in dx["top_dezenas"])
    w("**Decomposição (exploratória, não pré-registrada)** do walk-forward expansível, em nats "
      f"totais: ganho total {fmt(dx['ganho_total_nats'], 2)}; maiores contribuições: {tops}. "
      f"Sem as dezenas 10 e 26 o ganho é {fmt(dx['ganho_sem_10_26'], 2)}, ou seja, o modelo "
      f"perde para o nulo. Por período de teste: {fmt(dx['ganho_testes_ate_1545'], 2)} até o "
      f"concurso 1545 e {fmt(dx['ganho_testes_desde_1546'], 2)} a partir do 1546. Isso é "
      "coerente com H1, mas usa os mesmos dados que a geraram.\n")
    w("![calibração](figuras/etapa3_calibracao.png)\n")
    w("**Paradoxo da acurácia** (ilustração, janela móvel):\n")
    w("| Limiar | Previstos \"sai\" | Acertos | Acurácia | Precisão | Recall |")
    w("|---|---|---|---|---|---|")
    for c in wfm["confusao"]:
        prec = "—" if c["precision"] != c["precision"] else pct(c["precision"])
        w(f"| {fmt(c['threshold'], 2)} | {fmt(c['tp'] + c['fp'])} | {fmt(c['tp'])} | "
          f"{pct(c['accuracy'])} | {prec} | {pct(c['recall'], 2)} |")
    c05, c011 = wfm["confusao"]
    w(f"\nCom limiar de 0,5 o modelo nunca prevê que uma dezena sai e acerta "
      f"{pct(c05['accuracy'])} (a taxa base). Com limiar de 0,11 a precisão é "
      f"{pct(c011['precision'])}, praticamente a taxa base de 10%. A acurácia não serve para "
      "avaliar este problema, por isso a avaliação usa log-loss e Brier.\n")

    w("## 4. Estimativa bayesiana (beta-binomial)\n")
    w("τ é o desvio-padrão, entre dezenas, das probabilidades verdadeiras (0 = todas iguais "
      "a 10%), estimado por momentos.\n")
    w("| Período | τ | p a posteriori da 10 | da 26 | P(p₁₀ > 10%) | P(p₂₆ > 10%) |")
    w("|---|---|---|---|---|---|")
    for name in ("total", "1-1545", "1546-3091"):
        b = by[name]
        w(f"| {name.replace('-', '–')} | {fmt(b['tau'], 4)} | {pct(b['pm_10'], 2)} | "
          f"{pct(b['pm_26'], 2)} | {fmt(b['P_p10_maior_0.1'], 3)} | {fmt(b['P_p26_maior_0.1'], 3)} |")
    w("\nO prior é estimado nos mesmos dados (bayes empírico), então as probabilidades a "
      "posteriori herdam o problema post hoc. Mesmo assim mostram a escala: no trecho recente o "
      f"shrinkage leva a 10 de {pct(by['1546-3091']['phat_10'])} para "
      f"{pct(by['1546-3091']['pm_10'])}.\n")

    w("## 5. Pares e trincas (H2, confirmatório)\n")
    w(f"Esperado por par: {fmt(pr['esperado'], 2)} concursos (1/118 por concurso).\n")
    w(f"- Pares significativos: BH {len(pr['bh_signif'])}, Bonferroni {pr['bonf_signif']}.")
    w(f"- Qui² global: {fmt(pr['chi2'], 1)} (nulo: mediana {fmt(pr['chi2_null_p50_p95'][0], 1)}, "
      f"p95 {fmt(pr['chi2_null_p50_p95'][1], 1)}), p = {fp(pr['chi2_p'])}.")
    tdist = {int(k): v for k, v in pr["trinca_max_null_dist"].items()}
    w(f"- Trinca mais frequente: {pr['trinca_max']} vezes. No nulo, o máximo variou de "
      f"{min(tdist)} a {max(tdist)} (moda {max(tdist, key=tdist.get)}), p = "
      f"{fp(pr['trinca_max_p'])}: nenhuma trinca se repete mais do que o acaso produz.\n")
    w("| Par | Vezes | Esperado | Esperado dado as marginais | p | BH |")
    w("|---|---|---|---|---|---|")
    for e in pr["menores_p"]:
        w(f"| {e['a']}–{e['b']} | {e['count']} | {fmt(e['expected'], 1)} | "
          f"{fmt(e['expected_cond'], 1)} | {fp(e['p'])} | {fp(e['q_bh'])} |")
    pc = pr["exploratorio_chi2_p_dado_marginais"]
    w(f"\n**Leitura do teste pré-registrado:** o teste global rejeita H0 no limite "
      f"(p = {fp(pr['chi2_p'])} < 0,05). Nenhum par individual se destaca após correção.\n")
    w("**Exploratório (não pré-registrado):** o qui² de pares também cresce se as *dezenas* "
      "desviam, mesmo sem nenhuma associação entre elas. Repetindo o teste com um nulo que "
      "fixa exatamente a frequência de cada dezena e as 6 dezenas por concurso (cadeia de "
      "trocas em tabuleiro, 400 estados), "
      f"p = {fp(pc)} (nulo: mediana {fmt(pr['exploratorio_null_cond_p50_p95'][0], 1)}, "
      f"p95 {fmt(pr['exploratorio_null_cond_p50_p95'][1], 1)}). "
      + ("Ou seja, o excesso dos pares é explicado pelas marginais, sem sinal de associação "
         "entre dezenas." if pc > 0.1 else
         "Mesmo descontando as marginais, sobra excesso; isso vira hipótese nova, a registrar "
         "e testar fora da amostra.") + "\n")

    w("## 6. Dependência serial (H3, confirmatório)\n")
    w("| Defasagem | Sobreposição média | z | p | Bonferroni |")
    w("|---|---|---|---|---|")
    for o in se["overlap"]:
        w(f"| {o['lag']} | {fmt(o['mean'])} | {fmt(o['z'], 2)} | {fp(o['p'])} | {fp(o['p_bonf'])} |")
    r0 = se["runs_menores_p"][0]
    w(f"\nTeste de sequências por dezena: nenhuma significativa após BH (menor p = {fp(r0['p'])}, "
      f"dezena {r0['dezena']}, q = {fp(r0['q_bh'])}). **H3 não rejeitada.**\n")

    w("## 7. Análise de poder\n")
    w("| Viés | α | n (fórmula normal) | Poder real nesse n | n exato (≥ 80%) |")
    w("|---|---|---|---|---|")
    for s in po["uma_dezena"]:
        w(f"| 10% → {pct(s['p1'], 0)} | {s['alpha']} | {fmt(s['n_normal'])} | "
          f"{pct(s['poder_exato_em_n_normal'])} | {fmt(s['n_exato'])} |")
    ratios = [s["n_exato"] / s["n_normal"] - 1 for s in po["uma_dezena"]]
    n13b = next(s["n_exato"] for s in po["uma_dezena"] if s["p1"] == 0.13 and s["alpha"] != "0,05")
    w(f"\nA fórmula normal subestima o n necessário em {pct(min(ratios), 0)} a "
      f"{pct(max(ratios), 0)} (o teste exato é discreto e conservador). Com "
      f"{po['sorteios_2025']} sorteios por ano (2025), detectar 10% → 13% numa dezena específica "
      f"com Bonferroni leva {fmt(n13b / po['sorteios_2025'], 1)} anos de dados novos.\n")
    w("![poder](figuras/etapa3_poder.png)\n")
    w("| M | Poder do teste S |")
    w("|---|---|")
    for c in po["teste_S"]:
        w(f"| {c['M']} | {pct(c['poder'])} |")
    w(f"\nCenário: H1 verdadeira com as probabilidades a posteriori de 1546–3091 "
      f"({pct(po['cenario_p_min_max'][0], 2)} a {pct(po['cenario_p_min_max'][1], 2)}). "
      f"Pelo critério pré-registrado, **M = {po['M_escolhido']}** (concursos 3092–"
      f"{3091 + po['M_escolhido']}). Se o viés real for menor que o estimado (o shrinkage "
      "empírico ainda pode superestimá-lo), o poder cai.\n")

    w("## O que é confirmatório e o que é exploratório\n")
    w("| Análise | Natureza | Resultado |")
    w("|---|---|---|")
    w("| H1 — qualquer teste em 1–3091 | sensibilidade (dados já vistos) | sinais fracos e "
      "inconsistentes com um ponto de mudança em 2013 |")
    w("| H1 — teste prospectivo S | **confirmatório** | pendente, aguarda os concursos 3092–"
      f"{3091 + po['M_escolhido']} |")
    w(f"| H2 — pares | confirmatório | global rejeita no limite (p = {fp(pr['chi2_p'])}); "
      "nenhum par individual |")
    w(f"| H2 — pares dado as marginais | exploratório (não pré-registrado) | "
      f"p = {fp(pr['exploratorio_chi2_p_dado_marginais'])} |")
    w("| H3 — dependência serial | confirmatório | não rejeitada |")
    w("| Decomposição do walk-forward | exploratório (não pré-registrado) | ganho vem da 26 e da 10 |")
    w(f"\nTempo total de execução: {fmt(res['segundos'], 1)} s.")
    return "\n".join(L) + "\n"


def main():
    res = json.loads(RESULTS_JSON.read_text())
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    _style()
    fig_per_ball()
    fig_changepoint(res)
    fig_power(res)
    fig_calibration()
    REPORT.write_text(render(res))
    print(f"gravado {REPORT}")


if __name__ == "__main__":
    main()
