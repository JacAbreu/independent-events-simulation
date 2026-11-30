"""Roda todas as análises de uma vez e termina com uma visão geral.

Uso:
    python -m megasena.geral 3 14 15 32 47 59             # ou: make geral DEZENAS="3 14 15 32 47 59"
    python -m megasena.geral 3 14 15 32 47 59 --resumo    # só a visão geral

Na ordem, com as opções padrão de cada comando:
  1. megasena.prob --vies        chances exatas, simulação, histórico e cenário com viés
  2. megasena.todas --vies       as 50.063.860 combinações contra o histórico
  3. megasena.preditiva          média bayesiana entre máquina justa e com viés
  4. megasena.repetidas          quadras que mais se repetiram
  5. megasena.virada             Mega da Virada: sorteio e apostadores
  6. megasena.ordem analisar     ordem de extração (H5), se a ordem já foi baixada

Tudo num só processo e um passo de cada vez: o pico de RAM é o do passo mais pesado,
não a soma. Só os concursos 1–3091 entram (os seguintes ficam para o teste de H1),
salvo com --tudo, que vai até o último concurso.
"""

from __future__ import annotations

import argparse
import contextlib
import io as _io
import sys
import time

from . import ordem, periodo, preditiva, prob, repetidas, todas, virada
from .prob import NAMES, br, one_in, parse_bet, sig

STEPS = [
    ("prob", "Chances da aposta", "python -m megasena.prob {d} --vies"),
    ("todas", "Todas as combinações", "python -m megasena.todas {d} --vies"),
    ("preditiva", "Levando o histórico em conta", "python -m megasena.preditiva {d}"),
    ("repetidas", "Quadras repetidas", "python -m megasena.repetidas --faixa 4"),
    ("virada", "Mega da Virada", "python -m megasena.virada"),
    ("ordem", "Ordem de extração (H5)", "python -m megasena.ordem analisar"),
]


def pct(x: float, nd: int = 1) -> str:
    return br(100 * x, nd) + "%"


def run_step(name: str, dezenas: list[int], res: dict) -> int:
    args = [str(x) for x in dezenas]
    if name == "prob":
        return prob.main([*args, "--vies"], resumo=res)
    if name == "todas":
        return todas.main([*args, "--vies"] if len(dezenas) == 6 else ["--vies"], resumo=res)
    if name == "preditiva":
        return preditiva.main(args, resumo=res)
    if name == "repetidas":
        return repetidas.main(["--faixa", "4"], resumo=res)
    if name == "virada":
        return virada.main([], resumo=res)
    return ordem.analyze(resumo=res)


def overview(r: dict, times: dict) -> list[str]:
    """Visão geral: uma ou duas linhas por análise, com os números já calculados."""
    p, bet = r["prob"]["p"], r["prob"]["bet"]
    k = len(bet)
    L = [f"VISÃO GERAL: {' '.join(f'{x:02d}' for x in bet)} ({k} dezenas), {periodo.rotulo()}", ""]

    L.append("Chance em cada concurso (sorteio justo, exato):")
    L.append("   " + "   ".join(f"{NAMES[j]} {one_in(p[j])}" for j in (6, 5, 4)))
    h = r["prob"]["history"]
    odd = [NAMES[j] for j in (4, 5, 6) if h[j][2] < 0.05]
    L.append("No histórico: " + ", ".join(f"{NAMES[j]} {h[j][0]}x (acaso {sig(h[j][1])})" for j in (4, 5, 6))
             + ("  → normal para o acaso" if not odd else f"  → INCOMUM: {', '.join(odd)}"))

    t = r.get("todas", {})
    if "hit" in t:
        L.append(f"Entre as 50.063.860 combinações: {pct(t['more_quadras'], 2)} tiveram mais quadras que a sua"
                 f" (ela teve {t['hit']['quadra']}; o máximo foi {t['quadra_max']}).")
    elif k != 6:
        L.append("Entre as 50.063.860 combinações: a tabela é de 6 dezenas (sua aposta tem "
                 f"{k}); veja a seção 2 para o panorama geral.")

    L.append("")
    L.append("Cenários com viés (H1 NÃO confirmada; o teste usa os concursos 3092–3541):")
    b = r["prob"]["bias"]
    if 6 in b:
        line = f"   Se o desvio de 2013–2026 fosse real: sena fator {br(b[6], 3)} (1 em {br(1 / (p[6] * b[6]))})"
        if "more_favored" in t:
            line += f"; {pct(t['more_favored'][0])} das combinações ficariam melhores"
        L.append(line)
    if "factor_max" in t:
        L.append(f"   Fator de qualquer combinação nesse cenário: de {br(t['factor_min'], 3)} a "
                 f"{br(t['factor_max'], 3)} (a melhor ainda é sena 1 em {br(todas.TOTAL / t['factor_max'])})")
    pr = r.get("preditiva", {})
    if pr:
        f6 = pr["factors"].get(6)
        L.append(f"   Média bayesiana (justa × viciada): P(máquina justa) = {pct(pr['p_fair'])}"
                 + (f"; sena fator {br(f6, 3)}" if f6 is not None else ""))

    L.append("")
    L.append("Testes de aleatoriedade do histórico:")
    rp = r.get("repetidas", {})
    if rp:
        verdict = "normal" if min(rp["p_max"], rp["p_top"]) >= 0.05 else "um sinal 'incomum' (exploratório; 1 em 3 por acaso)"
        L.append(f"   Quadras repetidas: máximo {rp['max']}x ({rp['n_top']} quadras); p {br(rp['p_max'], 2)} e "
                 f"{br(rp['p_top'], 2)} → {verdict}")
    v = r.get("virada", {})
    if v:
        L.append(f"   Mega da Virada ({v['n']} edições): "
                 + ("nenhuma estatística foge do acaso" if not v["flagged"] else "fogem do acaso: " + ", ".join(v["flagged"]))
                 + f" (menor q = {br(v['min_q'], 2)})")
        rho, pv = v["spearman_regular"]
        L.append(f"   Apostadores preferem datas (até 31): Spearman {br(rho, 2)}"
                 f" ({'p < 0,001' if pv < 0.001 else 'p = ' + br(pv, 3)}) → padrão de quem aposta, não do sorteio")
    o = r.get("ordem", {}).get("h5")
    if o:
        L.append(f"   Ordem de extração (H5, pré-registrada): p = {br(o['p_spearman'], 3)} → "
                 + ("REJEITA o nulo" if o["p_spearman"] < 0.05 else "não rejeita o acaso")
                 + (" [com --tudo: exploratório; o registrado é 1–3091]" if periodo.tudo() else ""))
    elif "ordem" in times:
        L.append("   Ordem de extração (H5): não rodou (rode `python -m megasena.ordem baixar`)")

    L.append("")
    L.append("Conclusão: num sorteio justo toda combinação tem a mesma chance. Nada acima é")
    L.append("estratégia de aposta; os desvios são achados a auditar, não previsões.")
    L.append("Tempo: " + ", ".join(f"{n} {br(s, 1)} s" for n, s in times.items())
             + f"; total {br(sum(times.values()), 1)} s")
    return L


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m megasena.geral", description=__doc__.split("\n\n")[0])
    ap.add_argument("dezenas", type=int, nargs="+")
    ap.add_argument("--resumo", action="store_true", help="mostra só a visão geral (as análises rodam igual)")
    periodo.add_argument(ap)
    a = ap.parse_args(argv)
    if a.tudo:
        periodo.usar_tudo()
    try:
        parse_bet(a.dezenas)
    except ValueError as e:
        ap.error(str(e))

    res: dict[str, dict] = {}
    times: dict[str, float] = {}
    d = " ".join(str(x) for x in a.dezenas)
    for i, (name, title, cmd) in enumerate(STEPS, 1):
        res[name] = {}
        sink = _io.StringIO() if a.resumo else None
        if a.resumo:
            print(f"   {i}/{len(STEPS)} {title}...", file=sys.stderr, flush=True)
        else:
            print(f"\n{'=' * 78}\n{i}/{len(STEPS)}  {title.upper()}   ({cmd.format(d=d)})\n{'=' * 78}\n")
        t0 = time.perf_counter()
        with contextlib.redirect_stdout(sink) if sink else contextlib.nullcontext():
            code = run_step(name, a.dezenas, res[name])
        times[name] = time.perf_counter() - t0
        if code and name != "ordem":
            print(f"{name} terminou com erro (código {code})", file=sys.stderr)
            return code

    print(("" if a.resumo else f"\n{'=' * 78}\n") + "\n".join(overview(res, times)))
    if periodo.aviso():
        print("\n" + periodo.aviso())
    return 0


if __name__ == "__main__":
    sys.exit(main())
