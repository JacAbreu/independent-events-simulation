"""O que o modelo aprendeu com cada concurso novo (desde o fim do treino, 3091).

Uso: python -m megalearn.aprendizado        (make aprendizado)

Para cada concurso c de TRAIN_LAST até o último sorteado, retreina o modelo escolhido pelo
`make treinar` com os concursos 1..c (a mesma conta da versão atualizada do `palpite`) e mostra
o estado aprendido: P(viés) e ponto de mudança (bayes_ponto), probabilidade da dezena 10, as 6
mais prováveis e as dezenas cuja probabilidade mais mudou desde o 3091.

Usa os concursos 3092+ só como dados de treino, como a versão atualizada. NÃO calcula acertos,
ΔLL nem p-valor nesses concursos: o placar fica com o `conferir`, e a avaliação deles é do teste
confirmatório pré-registrado (HL1). O modelo e os hiperparâmetros continuam os escolhidos em 1–3091.
Grava reports/aprendizado.md.
"""

from __future__ import annotations

import argparse
from datetime import datetime

import numpy as np

from megasena import io

from . import data, golearn, models
from .palpite import TRAIN_LAST, default_models, pick

REPORT_MD = data.ROOT / "reports" / "aprendizado.md"
WATCH = 10  # a dezena do achado em aberto do explorer


def learned(spec: dict, last: int) -> dict:
    """Estado do modelo treinado com os concursos 1..last."""
    d = data.real_draws(last)
    path = data.write(data.SYNTH_DIR / f"real_1_{last}.u64", data.to_masks(d))
    out = golearn._run("predict", {"input": str(path), "draws": len(d), "model": spec})
    st = {"concurso": last, "p": np.array(out["probabilities"]), "sorteadas": sorted(int(x) for x in d[-1])}
    if "p_bias" in out:
        st["p_bias"], st["ponto"] = out["p_bias"], out["change_at"] + 1  # índice 0-based → concurso
    return st


def history(spec: dict, first: int, last: int) -> list[dict]:
    return [learned(spec, c) for c in range(first, last + 1)]


def pct(x: float, d: int = 2) -> str:
    return f"{100 * x:.{d}f}%".replace(".", ",")


def table(name: str, hist: list[dict]) -> list[str]:
    fmt = lambda b: " ".join(f"{x:02d}" for x in b)  # noqa: E731
    cp = "p_bias" in hist[0]
    L = [f"### {name}", "",
         "| Treino até | Sorteadas nesse concurso | " + ("P(viés) | Ponto de mudança | " if cp else "")
         + f"Dezena {WATCH} | 6 mais prováveis | Mudou? |",
         "|---|---|" + ("---|---|" if cp else "") + "---|---|---|"]
    prev = None
    for st in hist:
        top = pick(st["p"], 6)
        changed = "—" if prev is None else ("sim" if top != prev else "não")
        L.append(f"| {st['concurso']} | {fmt(st['sorteadas'])} | "
                 + (f"{pct(st['p_bias'], 1)} | {st['ponto']:.0f} | " if cp else "")
                 + f"{pct(st['p'][WATCH - 1])} | {fmt(top)} | {changed} |")
        prev = top
    a, b = hist[0], hist[-1]
    if len(hist) > 1:
        diff = b["p"] - a["p"]
        order = np.argsort(diff, kind="stable")
        line = lambda i: f"{i + 1:02d} ({pct(a['p'][i])} → {pct(b['p'][i])})"  # noqa: E731
        L += ["", f"Maiores mudanças de {a['concurso']} para {b['concurso']}:",
              "", "- subiram: " + ", ".join(line(i) for i in order[::-1][:5] if diff[i] > 0),
              "- desceram: " + ", ".join(line(i) for i in order[:5] if diff[i] < 0)]
    return L + [""]


def report(hists: dict[str, list[dict]], fams: dict[str, list[str]]) -> str:
    last = next(iter(hists.values()))[-1]["concurso"]
    L = ["# O que o modelo aprendeu com os concursos novos", "",
         f"Gerado por `python -m megalearn.aprendizado` em {datetime.now():%d/%m/%Y %H:%M}. Cada linha é o modelo "
         f"retreinado com os concursos 1 até o da linha (a primeira, {TRAIN_LAST}, é a versão congelada; a última, "
         f"{last}, é a atualizada do próximo palpite).", "",
         "Os concursos depois do 3091 entram só como dados de treino: aqui não há acertos, ΔLL nem p-valor neles "
         "(placar: `make conferir`; avaliação: teste confirmatório HL1). Um sorteio a mais mexe pouco em contagens "
         "de mais de 3 mil; mudanças grandes no topo seriam raras.", ""]
    for name, hist in hists.items():
        L.append(f"Modelo escolhido para: {', '.join(fams[name])}.")
        L.append("")
        L += table(name, hist)
    L += ["P(viés) = probabilidade a posteriori de a frequência de alguma dezena ter mudado num ponto do passado "
          "(contra \"sempre justo\"); ponto = concurso médio em que a mudança começaria, dado que há viés. "
          f"Ao acaso, toda dezena tem 10,00%.", ""]
    return "\n".join(L)


def main(argv=None) -> int:
    argparse.ArgumentParser(prog="python -m megalearn.aprendizado", description=__doc__.split("\n\n")[0]).parse_args(argv)
    last = int(io.load_clean()["Concurso"].max())
    fams: dict[str, list[str]] = {}
    for fam, name in default_models().items():
        fams.setdefault(name, []).append({"todo": "aprendizado do todo", "ponto": "aprendizado de um ponto em diante"
                                          }.get(fam, fam))
    hists = {}
    for name in fams:
        spec = models.spec(name)
        if spec["type"] not in models.GO_TYPES:
            print(f"{name}: só modelos do Go por enquanto", flush=True)
            continue
        hists[name] = history(spec, TRAIN_LAST, last)
    md = report(hists, fams)
    REPORT_MD.write_text(md)
    print(md)
    shown = REPORT_MD.relative_to(data.ROOT) if REPORT_MD.is_relative_to(data.ROOT) else REPORT_MD
    print(f"({shown} gravado)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
