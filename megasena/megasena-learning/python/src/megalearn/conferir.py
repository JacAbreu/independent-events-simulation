"""Confere os palpites registrados contra os resultados e mede o quão perto chegaram.

Uso: python -m megalearn.conferir

Por palpite: acertos do modelo e da aposta aleatória, chance de acertar ao menos
isso por acaso, faixa de prêmio, posição média das dezenas sorteadas no ranking do
modelo (ao acaso: 30,5) e ΔLL das 60 probabilidades contra o nulo de 10%.
No acumulado: acertos contra o esperado (z) e ΔLL total.
Palpite registrado depois do horário do sorteio não conta.
"""

from __future__ import annotations

import argparse
from datetime import date, datetime, time, timedelta

import numpy as np

from megasena import io, theory

from . import registro
from .palpite import TZ, version_of

P0 = 0.1
DRAW_EARLIEST = time(11, 0)  # sorteios de domingo começam às 11h; os demais às 21h (regras_caixa.md)
NAMES = {6: "sena", 5: "quina", 4: "quadra"}


def p_at_least(k: int, h: int) -> float:
    return float(sum(theory.p_hits(k, j) for j in range(h, min(k, 6) + 1)))


def prize(k: int, h: int) -> str:
    c = {f: n for f, n in theory.prize_counts(k, h).items() if n}
    return ", ".join(f"{n} {NAMES[f]}" for f, n in sorted(c.items(), reverse=True)) or "—"


DRAW_WEEKDAY = time(21, 0)  # terças, quintas (e demais dias da semana): a partir das 21h


def in_time(created: str, draw_date) -> bool:
    """Conservador: vale só se registrado antes das 11h do dia do sorteio."""
    deadline = datetime.combine(draw_date, DRAW_EARLIEST, TZ)
    return datetime.fromisoformat(created) < deadline


def bought_in_time(bought: str, draw_date) -> bool:
    """Aposta sua com comprovante da Caixa (`comprado_em`): vale se comprada antes do horário
    do sorteio daquele dia (domingo 11h, demais dias 21h). O comprovante é prova de horário
    independente do registro, por isso dispensa a margem conservadora de `in_time`."""
    t = DRAW_EARLIEST if draw_date.weekday() == 6 else DRAW_WEEKDAY
    return datetime.fromisoformat(bought) < datetime.combine(draw_date, t, TZ)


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


def traits(b: list[int]) -> tuple[int, int, int, int]:
    """Ímpares, baixas (1–30), soma e pares de consecutivos de uma aposta."""
    b = sorted(b)
    return (sum(x % 2 for x in b), sum(x <= 30 for x in b), sum(b),
            sum(1 for x, y in zip(b, b[1:]) if y == x + 1))


def when(r: dict) -> str:
    """Data e hora de uma aposta sua: a do comprovante, se houver, senão a do registro."""
    t = datetime.fromisoformat(r.get("comprado_em") or r["criado_em"])
    return f"{t:%d/%m %H:%M}" + (" (comprovante)" if "comprado_em" in r else "")


def virada_year_default(today: date | None = None) -> int:
    """Edição da Mega da Virada em jogo: a do ano corrente (a de 01/01 ainda é a do ano anterior)."""
    return ((today or datetime.now(TZ).date()) - timedelta(days=1)).year


def virada_concurso(df, ano: int) -> int | None:
    """Concurso da Mega da Virada de `ano` (sorteio em 31/12/ano ou 01/01/ano+1), se já está nos dados."""
    d = df["data"].dt.date
    hit = df[df["virada"] & ((d == date(ano, 12, 31)) | (d == date(ano + 1, 1, 1)))]
    return int(hit.index[0]) if len(hit) else None


def validate(c: int, row, drawn: list[int], bets: list[tuple[str, list[int]]], models: list) -> None:
    """Validação de um concurso sorteado: todos os palpites contra o resultado."""
    fmt = lambda b: " ".join(f"{x:02d}" for x in b)  # noqa: E731
    special = " — MEGA DA VIRADA" if row["virada"] else ""
    print(f"=== VALIDAÇÃO DO CONCURSO {c} ({row['data']:%d/%m/%Y}){special} ===\n")
    head = f"  {{:<{{w}}}}  {'dezenas ([xx] = saiu no sorteio)':<34}  acertou   prêmio   ímp  baixas  soma  consec"
    exp = "0,6 por aposta de 6"

    def line(label, b, w, hit=None):
        i, lo, sm, cs = traits(b)
        marked = "".join(f"[{x:02d}]" if hit is not None and x in hit else f" {x:02d} " for x in sorted(b))
        mid = (f"{f'{len(hit)} de {len(b)}':<8}  {prize(len(b), len(hit)):<8}" if hit is not None else f"{'':<18}")
        return f"  {label:<{w}}  {marked:<34}  {mid} {i:>4} {lo:>7} {sm:>5} {cs:>7}"

    seen, sug, paid, unpaid = set(), [], [], []
    for label, b in bets:
        if (label, tuple(b)) in seen:  # a aleatória é a mesma para congelado e atualizado
            continue
        seen.add((label, tuple(b)))
        kind, _, at = label.partition("|")
        hit = sorted(set(b) & set(drawn))
        if kind in ("paga", "palpite seu"):
            (paid if kind == "paga" else unpaid).append((f"registrada {at}", b, hit))
        else:
            sug.append((label, b, hit))
    w = max([len(t[0]) for t in sug + paid + unpaid] + [len("esperado (sorteio justo)")])
    print("  1) SORTEIO REAL")
    print(f"  {'':<{w}}  {'dezenas':<34}  {'':<18} ímp  baixas  soma  consec")
    print(line("sorteadas", drawn, w))
    print(f"  {'esperado (sorteio justo)':<{w}}  {'':<34}  {'':<18} {'3':>4} {'3':>7} {'183':>5} {'0,5':>7}\n")
    print("  2) PALPITES SUGERIDOS (modelo, controles aleatórios e estratégias: sugestões registradas, não apostas)")
    if sug:
        print(head.format("palpite", w=w))
        for label, b, hit in sorted(sug, key=lambda t: -len(t[2])):  # quem acertou mais primeiro
            print(line(label, b, w, hit))
    else:
        print("  nenhum palpite registrado para este concurso")
    print(f"  (ao acaso: {exp})\n")
    for title, xs, none in (("3) SUAS APOSTAS PAGAS", paid, "nenhuma aposta paga registrada para este concurso"),
                            ("4) SEUS PALPITES (escolhidos por você, não apostados)", unpaid,
                             "nenhum palpite seu registrado para este concurso")):
        print(f"  {title}")
        if xs:
            print(head.format("", w=w))
            for label, b, hit in xs:
                print(line(label, b, w, hit))
        else:
            print(f"  {none}")
        print()
    print("  (ímp = ímpares; baixas = 1–30; consec = pares de dezenas seguidas. As características não mudam a")
    print("   chance de acertar; servem para ver se o palpite e o sorteio são \"típicos\".)\n")
    shown = set()
    for name, r, sc in models:
        key = tuple(r["probabilidades"])
        if key in shown:
            print(f"  {name}: mesmas probabilidades da versão acima.\n")
            continue
        shown.add(key)
        p = np.array(r["probabilidades"])
        rank = np.empty(60)
        rank[np.lexsort((np.arange(60), -p))] = np.arange(1, 61)
        print(f"  Como o modelo {name} via as sorteadas (posição no ranking de 60 e probabilidade):")
        print("    " + "   ".join(f"{x:02d}: {int(rank[x - 1])}º {100 * p[x - 1]:.1f}%".replace(".", ",")
                                  for x in drawn))
        mr = f"{sc['mean_rank']:.1f}".replace(".", ",")
        dl = f"{sc['delta_ll']:+.2e}".replace(".", ",")
        print(f"    posição média {mr} (acaso: 30,5; menor = mais perto); ΔLL {dl} (positivo = melhor que o nulo)")
        if sc["hits_model"]:
            pm = f"{sc['p_model']:.1%}".replace(".", ",")
            print(f"    chance de acertar {sc['hits_model']} ou mais ao acaso: {pm}")
        print()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m megalearn.conferir", description=__doc__.split("\n\n")[0])
    ap.add_argument("--virada", type=int, nargs="?", const=virada_year_default(), metavar="ANO",
                    help="só a Mega da Virada do ANO (padrão: a edição deste ano)")
    a = ap.parse_args(argv)
    recs = registro.effective(registro.load())
    if not recs:
        print("Nenhum palpite registrado ainda. Peça um com: python -m megalearn.palpite")
        return 0
    df = io.load_clean().set_index("Concurso")
    # apostas da Virada registradas antes de se saber o número do concurso: resolve pela data
    recs = [{**r, "concurso": virada_concurso(df, r["virada"])} if r.get("virada") and r.get("concurso") is None
            else r for r in recs]
    if a.virada:
        vc = virada_concurso(df, a.virada)
        recs = [r for r in recs if r.get("virada") == a.virada or (vc is not None and r["concurso"] == vc)]
        print(f"MEGA DA VIRADA {a.virada}: " + (f"concurso {vc}\n" if vc else "ainda não sorteada\n"))
        if not recs:
            print(f"Nenhum palpite ou aposta registrada para a Mega da Virada {a.virada}. "
                  f'Registre com: make virada APOSTAS="..."')
            return 0
    fmt = lambda b: " ".join(f"{x:02d}" for x in b)  # noqa: E731
    done: dict[str, list[dict]] = {}
    pending, late, user = [], [], []
    strat_acc: dict[str, list[tuple[int, int]]] = {}  # estratégia -> [(dezenas, acertos)]
    # concurso -> {"row", "drawn", "bets": [(rótulo, aposta)], "models": [(rótulo, registro, score)]}
    by_draw: dict[int, dict] = {}
    for r in recs:
        if r["concurso"] not in df.index:
            pending.append(r)
            continue
        row = df.loc[r["concurso"]]
        drawn = [int(row[f"d{i}"]) for i in range(1, 7)]
        ok = (bought_in_time(r["comprado_em"], row["data"].date()) if r.get("tipo") == "usuario" and "comprado_em" in r
              else in_time(r["criado_em"], row["data"].date()))
        if not ok:
            late.append(r)
            continue
        g = by_draw.setdefault(r["concurso"], {"row": row, "drawn": drawn, "bets": [], "models": []})
        if r.get("tipo") == "estrategia":
            g["bets"].append((f"estratégia {r['estrategia']}", r["aposta"]))
            strat_acc.setdefault(r["estrategia"], []).append((len(r["aposta"]), len(set(r["aposta"]) & set(drawn))))
        elif r.get("tipo") == "usuario":
            for b in r["apostas"]:
                g["bets"].append((f"{'paga' if registro.paid(r) else 'palpite seu'}|{when(r)}", b))
                user.append((len(b), len(set(b) & set(drawn)), r["concurso"], registro.paid(r)))
        else:
            sc = score(r, drawn)
            name = f"{r['modelo']['name']}, {version_of(r)} (treino 1–{r['treino_ate']})"
            done.setdefault(name, []).append(sc)
            g["models"].append((name, r, sc))
            g["bets"].append((f"modelo {r['modelo']['name']} {version_of(r)}", r["aposta_modelo"]))
            g["bets"].append(("aleatória (controle)", r["aposta_aleatoria"]))

    for c, g in sorted(by_draw.items()):
        validate(c, g["row"], g["drawn"], g["bets"], g["models"])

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
    if strat_acc:
        print("ACUMULADO das estratégias de comparação (acaso: 0,6 acerto por aposta de 6)")
        for nome, xs in strat_acc.items():
            h = sum(x for _, x in xs)
            e = sum(k * 0.1 for k, _ in xs)
            var = sum(k * 0.1 * 0.9 * (60 - k) / 59 for k, _ in xs)
            print(f"  {nome:<14}{len(xs)} concurso(s), {h} acertos, esperado {e:.1f}, z = {(h - e) / np.sqrt(var):+.2f}")
        print()
    # apostas pagas e palpites não apostados nunca se somam
    for is_paid, title in ((True, "das SUAS APOSTAS PAGAS"), (False, "dos SEUS PALPITES (não apostados)")):
        xs = [u for u in user if u[3] == is_paid]
        if xs:
            h = sum(x for _, x, _, _ in xs)
            e = sum(k * 0.1 for k, _, _, _ in xs)
            cs = sorted({c for _, _, c, _ in xs})
            print(f"ACUMULADO {title}: {len(xs)} aposta(s) no(s) concurso(s) {', '.join(map(str, cs))}; "
                  f"{h} acertos, esperado ao acaso {e:.1f}".replace(".", ","))
    for r in late:
        print(f"Concurso {r['concurso']}: palpite registrado em {r['criado_em']}, depois do sorteio — não conta.")
    waiting: dict[str, list[tuple[str, list[int]]]] = {}
    for r in pending:
        key = f"Concurso {r['concurso']}" if r["concurso"] is not None else f"Mega da Virada {r['virada']}"
        w = waiting.setdefault(key, [])
        if r.get("tipo") == "usuario":
            kind = "aposta paga" if registro.paid(r) else "palpite seu"
            w += [(f"{kind}, registrado {when(r)}", b) for b in r["apostas"]]
        elif r.get("tipo") == "estrategia":
            w.append((f"estratégia {r['estrategia']}", r["aposta"]))
        else:
            w.append((f"modelo {r['modelo']['name']} {version_of(r)}", r["aposta_modelo"]))
            if ("aleatória (controle)", r["aposta_aleatoria"]) not in w:
                w.append(("aleatória (controle)", r["aposta_aleatoria"]))
    for c, w in waiting.items():
        n = max(len(lb) for lb, _ in w)
        print(f"\n{c}: aguardando o sorteio ({len(w)} palpites registrados)")
        for lb, b in w:
            print(f"  {lb:<{n}}  {fmt(b)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
