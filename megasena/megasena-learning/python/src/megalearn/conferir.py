"""Confere os palpites registrados contra os resultados e mede o quão perto chegaram.

Uso: python -m megalearn.conferir

Por palpite: acertos do modelo e da aposta aleatória, chance de acertar ao menos
isso por acaso, faixa de prêmio, posição média das dezenas sorteadas no ranking do
modelo (ao acaso: 30,5) e ΔLL das 60 probabilidades contra o nulo de 10%.
No acumulado: acertos contra o esperado (z) e ΔLL total.
Palpite registrado depois do horário do sorteio não conta.
"""

from __future__ import annotations

from datetime import datetime, time

import numpy as np

from megasena import io, theory

from . import registro
from .palpite import TZ

P0 = 0.1
DRAW_EARLIEST = time(11, 0)  # sorteios de domingo começam às 11h; os demais às 21h (regras_caixa.md)
NAMES = {6: "sena", 5: "quina", 4: "quadra"}


def p_at_least(k: int, h: int) -> float:
    return float(sum(theory.p_hits(k, j) for j in range(h, min(k, 6) + 1)))


def prize(k: int, h: int) -> str:
    c = {f: n for f, n in theory.prize_counts(k, h).items() if n}
    return ", ".join(f"{n} {NAMES[f]}" for f, n in sorted(c.items(), reverse=True)) or "—"


def in_time(created: str, draw_date) -> bool:
    """Conservador: vale só se registrado antes das 11h do dia do sorteio."""
    deadline = datetime.combine(draw_date, DRAW_EARLIEST, TZ)
    return datetime.fromisoformat(created) < deadline


def score(rec: dict, drawn: list[int]) -> dict:
    k = rec["dezenas"]
    p = np.array(rec["probabilidades"])
    y = np.zeros(60)
    y[np.array(drawn) - 1] = 1
    ll = lambda q: float(np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))  # noqa: E731
    rank = np.empty(60)
    rank[np.lexsort((np.arange(60), -p))] = np.arange(1, 61)
    hm = len(set(rec["aposta_modelo"]) & set(drawn))
    hr = len(set(rec["aposta_aleatoria"]) & set(drawn))
    return {"hits_model": hm, "hits_random": hr, "expected": k * 6 / 60,
            "var": k * 0.1 * 0.9 * (60 - k) / 59,
            "p_model": p_at_least(k, hm), "prize_model": prize(k, hm), "prize_random": prize(k, hr),
            "mean_rank": float(rank[np.array(drawn) - 1].mean()),
            "delta_ll": ll(p) - ll(np.full(60, P0))}


def main(argv=None) -> int:
    recs = registro.load()
    if not recs:
        print("Nenhum palpite registrado ainda. Peça um com: python -m megalearn.palpite")
        return 0
    df = io.load_clean().set_index("Concurso")
    fmt = lambda b: " ".join(f"{x:02d}" for x in b)  # noqa: E731
    done: dict[str, list[dict]] = {}
    pending, late, user = [], [], []
    for r in recs:
        if r["concurso"] not in df.index:
            pending.append(r)
            continue
        row = df.loc[r["concurso"]]
        drawn = [int(row[f"d{i}"]) for i in range(1, 7)]
        if not in_time(r["criado_em"], row["data"].date()):
            late.append(r)
            continue
        if r.get("tipo") == "usuario":
            print(f"Concurso {r['concurso']} ({row['data']:%d/%m/%Y}) — sorteadas: {fmt(drawn)} — suas apostas")
            for b in r["apostas"]:
                h = len(set(b) & set(drawn))
                user.append((len(b), h))
                print(f"  {fmt(b)}: {h} acerto(s), prêmio: {prize(len(b), h)}")
            print()
            continue
        s = score(r, drawn)
        name = r["modelo"]["name"]
        done.setdefault(name, []).append(s)
        print(f"Concurso {r['concurso']} ({row['data']:%d/%m/%Y}) — sorteadas: {fmt(drawn)} — modelo {name}")
        print(f"  Modelo    {fmt(r['aposta_modelo'])}: {s['hits_model']} acerto(s), prêmio: {s['prize_model']}; "
              f"ao acaso, chance de ≥{s['hits_model']} = {s['p_model']:.2%}")
        print(f"  Aleatória {fmt(r['aposta_aleatoria'])}: {s['hits_random']} acerto(s), prêmio: {s['prize_random']}")
        print(f"  Posição média das sorteadas no ranking do modelo: {s['mean_rank']:.1f} (acaso: 30,5; menor = mais perto)")
        print(f"  ΔLL das 60 probabilidades: {s['delta_ll']:+.2e} (positivo = melhor que o nulo)\n")

    for name, ss in done.items():
        hm = sum(s["hits_model"] for s in ss)
        hr = sum(s["hits_random"] for s in ss)
        e = sum(s["expected"] for s in ss)
        z = (hm - e) / np.sqrt(sum(s["var"] for s in ss))
        print(f"ACUMULADO do modelo {name} ({len(ss)} palpite(s) conferido(s))")
        print(f"  Acertos do modelo: {hm}   aleatória: {hr}   esperado ao acaso: {e:.1f}   z do modelo = {z:+.2f}")
        print(f"  Posição média das sorteadas: {np.mean([s['mean_rank'] for s in ss]):.1f} (acaso: 30,5)")
        print(f"  ΔLL somado: {sum(s['delta_ll'] for s in ss):+.2e}\n")
    if done:
        print("Com poucos palpites isso é ruído; |z| > 2 só começa a significar algo com dezenas de concursos.")
    if user:
        h = sum(x for _, x in user)
        e = sum(k * 0.1 for k, _ in user)
        print(f"SUAS APOSTAS ({len(user)} conferida(s)): {h} acertos, esperado ao acaso {e:.1f}")
    for r in late:
        print(f"Concurso {r['concurso']}: palpite registrado em {r['criado_em']}, depois do sorteio — não conta.")
    for r in pending:
        quem = (f"suas {len(r['apostas'])} apostas" if r.get("tipo") == "usuario"
                else f"modelo: {fmt(r['aposta_modelo'])}")
        print(f"Concurso {r['concurso']}: aguardando o sorteio ({quem}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
