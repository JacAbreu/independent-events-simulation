"""Pede ao modelo um palpite para o próximo concurso e o registra antes do sorteio.

Uso:
    python -m megalearn.palpite                 # 6 dezenas para o próximo concurso
    python -m megalearn.palpite --dezenas 8
    python -m megalearn.palpite --modelo logistica
    python -m megalearn.palpite --minhas "10 35 37 38 45 53/04 18 21 35 37 60"   # registra números seus
    python -m megalearn.palpite --minhas "..." --paga      # ... que você apostou na Caixa
    python -m megalearn.palpite --minhas "..." --concurso 3096 --comprado "08/12/2026 17:40"
        # registro depois do sorteio, com o horário do comprovante da Caixa

Cada modelo registra duas versões (desde 02/12/2026):
  congelado   treinado só com 1–3091; os concursos 3092 em diante ficam reservados ao
              teste de H1/HL1, e cada palpite é um teste fora da amostra limpo;
  atualizado  treinado com todos os concursos já sorteados. Também é prospectivo (prevê
              antes do sorteio), mas o modelo e os hiperparâmetros continuam os escolhidos
              no treino em 1–3091: os concursos novos só entram como dados, nunca na escolha. Junto com o palpite do modelo é registrada uma aposta aleatória
(seed fixa), o grupo de controle para a comparação em `megalearn.conferir`.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np

from megasena import io

from . import data, estrategias, golearn, hgb, models, registro

TZ = ZoneInfo("America/Sao_Paulo")
TRAIN_LAST = data.LAST_SEEN
SEED_RANDOM = 20261130


def default_models() -> dict[str, str]:
    """Os modelos escolhidos pelo último `megalearn.treino`, um por aprendizado
    ({"todo": ..., "ponto": ...}); sem treino, o de contagem expansível."""
    path = data.ROOT / "reports" / "treino.json"
    if path.exists():
        chosen = json.loads(path.read_text())["escolhido"]
        return chosen if isinstance(chosen, dict) else {"todo": chosen}
    return {"todo": "bayes_expansivel"}


LABEL = {"todo": "aprendizado do todo", "ponto": "aprendizado de um ponto em diante"}
VERSIONS = ("congelado", "atualizado")


def version_of(rec: dict) -> str:
    """Registros antigos não têm o campo: treino até TRAIN_LAST é o congelado."""
    return rec.get("versao_treino") or ("congelado" if rec.get("treino_ate") == TRAIN_LAST else "atualizado")


def probabilities(spec: dict, last: int = TRAIN_LAST) -> np.ndarray:
    d = data.real_draws(last)
    masks = data.to_masks(d)
    path = data.write(data.SYNTH_DIR / f"real_1_{last}.u64", masks)
    if spec["type"] == "hgb":
        f = hgb.features(path, len(d), 1, data.SYNTH_DIR / f"f_real_1_{last}.f32")
        return hgb.predict(spec, f[0], masks)
    out = golearn._run("predict", {"input": str(path), "draws": len(d), "model": spec})
    return np.array(out["probabilities"])


def pick(p: np.ndarray, k: int) -> list[int]:
    """As k dezenas de maior probabilidade (empate: a menor dezena)."""
    order = np.lexsort((np.arange(60), -p))
    return sorted(int(i) + 1 for i in order[:k])


def random_bet(concurso: int, k: int) -> list[int]:
    rng = np.random.default_rng([SEED_RANDOM, concurso, k])
    return sorted(int(x) + 1 for x in rng.choice(60, k, replace=False))


def make_record(concurso: int, k: int, spec: dict, p: np.ndarray, now: datetime,
                last: int = TRAIN_LAST) -> dict:
    return {
        "concurso": concurso,
        "criado_em": now.isoformat(timespec="seconds"),
        "modelo": spec,
        "treino_ate": last,
        "versao_treino": "congelado" if last == TRAIN_LAST else "atualizado",
        "versao": registro.code_version(),
        "dezenas": k,
        "aposta_modelo": pick(p, k),
        "aposta_aleatoria": random_bet(concurso, k),
        "probabilidades": [round(float(x), 6) for x in p],
    }


def parse_bets(text: str) -> list[list[int]]:
    bets = []
    for part in text.split("/"):
        b = sorted(int(x) for x in part.split())
        if not 6 <= len(b) <= 20 or len(set(b)) != len(b) or not all(1 <= x <= 60 for x in b):
            raise SystemExit(f"aposta inválida: {part!r} (6 a 20 dezenas distintas, de 1 a 60)")
        bets.append(b)
    return bets


def user_record(concurso: int, bets: list[list[int]], spec: dict, p: np.ndarray, now: datetime) -> dict:
    return {"tipo": "usuario", "concurso": concurso, "criado_em": now.isoformat(timespec="seconds"),
            "modelo": spec, "treino_ate": TRAIN_LAST, "versao": registro.code_version(),
            "apostas": bets, "probabilidades": [round(float(x), 6) for x in p]}


def ranks(p: np.ndarray) -> np.ndarray:
    """Posição de cada dezena (índice 0..59) no ranking do modelo: 1 = mais provável."""
    r = np.empty(60)
    r[np.lexsort((np.arange(60), -p))] = np.arange(1, 61)
    return r


def show_user(rec: dict, p: np.ndarray) -> None:
    fmt = lambda b: " ".join(f"{x:02d}" for x in b)  # noqa: E731
    r = ranks(p)
    top = pick(p, 6)
    alvo = f"a Mega da Virada {rec['virada']}" if rec.get("virada") else f"o concurso {rec['concurso']}"
    print(f"Suas apostas para {alvo}, vistas pelo modelo {rec['modelo']['name']}\n")
    print(f"  {'aposta':<20}{'acertos esperados':>18}{'posição média':>15}   em comum com o modelo")
    for b in rec["apostas"]:
        idx = np.array(b) - 1
        common = sorted(set(b) & set(top))
        print(f"  {fmt(b):<20}{p[idx].sum():>18.3f}{r[idx].mean():>15.1f}   {fmt(common) or '—'}")
    k = len(rec["apostas"][0])
    print(f"\n  Sorteio justo: {k * 0.1:.3f} acertos esperados e posição média 30,5 para qualquer aposta.")
    print(f"  Palpite do modelo: {fmt(top)} ({p[np.array(top) - 1].sum():.3f} acertos esperados).")
    after = "make conferir-virada" if rec.get("virada") else "make conferir"
    print("\n  " + ("Registradas como APOSTAS PAGAS." if rec.get("paga") else
                    "Registradas como PALPITES SEUS (não apostados). Se apostar, rode de novo com PAGA=1."))
    print(f"\nRegistrado. Depois do sorteio, `{after}` mostra os acertos das suas apostas ao lado")
    print("do palpite do modelo e da aposta aleatória.")


def already(old: dict, new: dict, alvo: str) -> int:
    """Apostas idênticas já registradas: não duplica; com --paga, marca a antiga como paga (correção)."""
    print(f"Essas apostas já estão registradas para {alvo} (em {old['criado_em'][:16]}).")
    if new["paga"] and not registro.paid(old):
        registro.append(registro.correction(old, True, new["criado_em"], "marcada como paga com --paga"))
        print("Estavam como palpite seu (não apostado); agora constam como PAGAS.")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m megalearn.palpite", description=__doc__.split("\n\n")[0])
    ap.add_argument("--dezenas", type=int, default=6, help="dezenas no palpite, 6 a 15 (padrão 6)")
    ap.add_argument("--modelo", help="padrão: o escolhido pelo último `make treinar`")
    ap.add_argument("--concurso", type=int, help="concurso alvo (padrão: o próximo depois do último nos dados)")
    ap.add_argument("--minhas", help='registra as suas apostas, separadas por "/", para conferir depois')
    ap.add_argument("--virada", type=int, nargs="?", const=-1, metavar="ANO",
                    help="com --minhas: apostas para a Mega da Virada do ANO (padrão: a deste ano); "
                         "o número do concurso é resolvido pela data quando ele for sorteado")
    ap.add_argument("--paga", action="store_true",
                    help="com --minhas: as apostas foram pagas na Caixa (sem isso, ficam como palpite seu, "
                         "não apostado); repetir com --paga marca como paga uma aposta já registrada")
    ap.add_argument("--comprado", help='horário do comprovante da Caixa, "dd/mm/aaaa hh:mm" (com --minhas); '
                                       "permite registrar depois do sorteio")
    a = ap.parse_args(argv)
    if not 6 <= a.dezenas <= 15:
        ap.error("--dezenas precisa estar entre 6 e 15")

    last = int(io.load_clean()["Concurso"].max())
    alvo = a.concurso or last + 1
    bought = None
    if a.comprado:
        if not a.minhas:
            ap.error("--comprado só vale com --minhas")
        try:
            bought = datetime.strptime(a.comprado, "%d/%m/%Y %H:%M").replace(tzinfo=TZ)
        except ValueError:
            ap.error(f'--comprado inválido: {a.comprado!r} (use "dd/mm/aaaa hh:mm")')
        if bought > datetime.now(TZ):
            ap.error("--comprado está no futuro")
    if a.paga and not a.minhas:
        ap.error("--paga só vale com --minhas")
    if a.virada is not None:
        if not a.minhas:
            ap.error("--virada só vale com --minhas")
        from .conferir import virada_concurso, virada_year_default
        ano = virada_year_default() if a.virada == -1 else a.virada
        vc = virada_concurso(io.load_clean().set_index("Concurso"), ano)
        if vc is not None and not bought:
            print(f"A Mega da Virada {ano} já foi sorteada (concurso {vc}). Para registrar depois do sorteio, "
                  "informe o horário do comprovante com --comprado.", file=sys.stderr)
            return 1
        spec = models.spec(next(iter(default_models().values())))
        rec = user_record(vc, parse_bets(a.minhas), spec, p := probabilities(spec), datetime.now(TZ))
        rec["virada"] = ano
        if bought:
            rec["comprado_em"] = bought.isoformat(timespec="seconds")
        rec["paga"] = bool(a.paga or bought)
        dup = [r for r in registro.effective(registro.load()) if r.get("tipo") == "usuario"
               and r.get("virada") == ano and r["apostas"] == rec["apostas"]]
        if dup:
            return already(dup[0], rec, f"a Mega da Virada {ano}")
        registro.append(rec)
        show_user(rec, p)
        return 0
    if alvo <= last and not bought:
        print(f"O concurso {alvo} já foi sorteado (os dados vão até o {last}). "
              "Palpite só vale para concurso futuro.", file=sys.stderr)
        return 1
    chosen = {"escolhido": a.modelo} if a.modelo else default_models()
    if a.minhas:
        spec = models.spec(next(iter(chosen.values())))
        rec = user_record(alvo, parse_bets(a.minhas), spec, p := probabilities(spec), datetime.now(TZ))
        if bought:
            rec["comprado_em"] = bought.isoformat(timespec="seconds")
        rec["paga"] = bool(a.paga or bought)
        dup = [r for r in registro.effective(registro.load()) if r.get("tipo") == "usuario"
               and r["concurso"] == alvo and r["apostas"] == rec["apostas"]]
        if dup:
            return already(dup[0], rec, f"o concurso {alvo}")
        registro.append(rec)
        show_user(rec, p)
        return 0

    fmt = lambda b: " ".join(f"{x:02d}" for x in b)  # noqa: E731
    pct = lambda x: f"{x:.1%}".replace(".", ",")  # noqa: E731
    print(f"Palpite para o concurso {alvo}: versão congelada (treino 1–{TRAIN_LAST}) "
          f"e atualizada (treino 1–{last})")
    done: set[str] = set()
    new = 0  # registros gravados nesta execução
    for fam, name in chosen.items():
        if name in done:  # o mesmo modelo venceu os dois aprendizados
            print(f"\n  [{LABEL.get(fam, fam)}] mesmo modelo acima ({name})")
            continue
        done.add(name)
        spec = models.spec(name)
        print(f"\n  [{LABEL.get(fam, fam)}] modelo {name}")
        for upto in dict.fromkeys((TRAIN_LAST, last)):  # sem concurso novo, as duas coincidem
            ver = "congelado" if upto == TRAIN_LAST else "atualizado"
            prev = [r for r in registro.load() if r.get("tipo") is None and r["concurso"] == alvo
                    and r["modelo"]["name"] == name and r["dezenas"] == a.dezenas and version_of(r) == ver]
            if prev:
                print(f"    {ver:<11} {fmt(prev[0]['aposta_modelo'])}   (já registrado em {prev[0]['criado_em'][:16]})")
                continue
            p = probabilities(spec, upto)
            rec = make_record(alvo, a.dezenas, spec, p, datetime.now(TZ), upto)
            rec["aprendizado"] = fam
            registro.append(rec)
            new += 1
            print(f"    {ver:<11} {fmt(rec['aposta_modelo'])}   (treino 1–{upto}; "
                  f"probabilidades {pct(p.min())} a {pct(p.max())})")
            print("                " + "  ".join(pct(p[x - 1]) for x in rec["aposta_modelo"]))
    print(f"\n  Aleatória:  {fmt(random_bet(alvo, a.dezenas))}   (grupo de controle, a mesma para as duas versões)")

    print(f"\n  Estratégias de comparação (regras fixas, concursos 1–{last}; ver megalearn.estrategias)")
    done_s = {r["estrategia"]: r for r in registro.load() if r.get("tipo") == "estrategia"
              and r["concurso"] == alvo and len(r["aposta"]) == a.dezenas}
    for nome, aposta in estrategias.bets(data.real_draws(last), alvo, a.dezenas).items():
        if nome in done_s:
            r = done_s[nome]
            print(f"    {nome:<14}{fmt(r['aposta'])}   (já registrada em {r['criado_em'][:16]})")
            continue
        new += 1
        registro.append({"tipo": "estrategia", "concurso": alvo, "criado_em": datetime.now(TZ).isoformat(timespec="seconds"),
                         "estrategia": nome, "regra": estrategias.RULES[nome], "treino_ate": last,
                         "versao": registro.code_version(), "aposta": aposta})
        print(f"    {nome:<14}{fmt(aposta)}")
    print("\nSe o sorteio for justo, a chance de acertar é a mesma de qualquer aposta; o registro serve")
    print("para medir, com o tempo, se algum dos aprendizados chega mais perto do que o acaso.")
    where = registro.PATH.relative_to(data.ROOT) if registro.PATH.is_relative_to(data.ROOT) else registro.PATH
    if new:
        print(f"{new} registro(s) novo(s) em {where}. Faça commit antes do sorteio;")
    else:
        print(f"Nada novo: o concurso {alvo} já estava todo registrado em {where}.")
    print("Depois do sorteio: make -C ../megasena-explorer atualizar e make conferir")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
