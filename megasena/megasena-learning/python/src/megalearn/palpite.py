"""Pede ao modelo um palpite para o próximo concurso e o registra antes do sorteio.

Uso:
    python -m megalearn.palpite                 # 6 dezenas para o próximo concurso
    python -m megalearn.palpite --dezenas 8
    python -m megalearn.palpite --modelo logistica
    python -m megalearn.palpite --minhas "10 35 37 38 45 53/04 18 21 35 37 60"   # registra as suas

O modelo é treinado só com os concursos 1–3091 (congelado): os concursos 3092 em
diante estão reservados ao teste de H1, e assim cada palpite também é um teste
fora da amostra. Junto com o palpite do modelo é registrada uma aposta aleatória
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

from . import data, golearn, hgb, models, registro

TZ = ZoneInfo("America/Sao_Paulo")
TRAIN_LAST = data.LAST_SEEN
SEED_RANDOM = 20261130


def default_model() -> str:
    """O modelo escolhido pelo último `megalearn.treino` (ou o de contagem, se não houver)."""
    path = data.ROOT / "reports" / "treino.json"
    if path.exists():
        return json.loads(path.read_text())["escolhido"]
    return "bayes_expansivel"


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


def make_record(concurso: int, k: int, spec: dict, p: np.ndarray, now: datetime) -> dict:
    return {
        "concurso": concurso,
        "criado_em": now.isoformat(timespec="seconds"),
        "modelo": spec,
        "treino_ate": TRAIN_LAST,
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
    print(f"Suas apostas para o concurso {rec['concurso']}, vistas pelo modelo {rec['modelo']['name']}\n")
    print(f"  {'aposta':<20}{'acertos esperados':>18}{'posição média':>15}   em comum com o modelo")
    for b in rec["apostas"]:
        idx = np.array(b) - 1
        common = sorted(set(b) & set(top))
        print(f"  {fmt(b):<20}{p[idx].sum():>18.3f}{r[idx].mean():>15.1f}   {fmt(common) or '—'}")
    k = len(rec["apostas"][0])
    print(f"\n  Sorteio justo: {k * 0.1:.3f} acertos esperados e posição média 30,5 para qualquer aposta.")
    print(f"  Palpite do modelo: {fmt(top)} ({p[np.array(top) - 1].sum():.3f} acertos esperados).")
    print("\nRegistrado. Depois do sorteio, `make conferir` mostra os acertos das suas apostas ao lado")
    print("do palpite do modelo e da aposta aleatória.")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m megalearn.palpite", description=__doc__.split("\n\n")[0])
    ap.add_argument("--dezenas", type=int, default=6, help="dezenas no palpite, 6 a 15 (padrão 6)")
    ap.add_argument("--modelo", help="padrão: o escolhido pelo último `make treinar`")
    ap.add_argument("--concurso", type=int, help="concurso alvo (padrão: o próximo depois do último nos dados)")
    ap.add_argument("--minhas", help='registra as suas apostas, separadas por "/", para conferir depois')
    a = ap.parse_args(argv)
    if not 6 <= a.dezenas <= 15:
        ap.error("--dezenas precisa estar entre 6 e 15")

    last = int(io.load_clean()["Concurso"].max())
    alvo = a.concurso or last + 1
    if alvo <= last:
        print(f"O concurso {alvo} já foi sorteado (os dados vão até o {last}). "
              "Palpite só vale para concurso futuro.", file=sys.stderr)
        return 1
    spec = models.spec(a.modelo or default_model())
    if a.minhas:
        rec = user_record(alvo, parse_bets(a.minhas), spec, p := probabilities(spec), datetime.now(TZ))
        registro.append(rec)
        show_user(rec, p)
        return 0
    for r in registro.load():
        if r.get("tipo") == "usuario":
            continue
        if r["concurso"] == alvo and r["modelo"]["name"] == spec["name"] and r["dezenas"] == a.dezenas:
            print(f"Já existe palpite deste modelo para o concurso {alvo} com {a.dezenas} dezenas "
                  f"(registrado em {r['criado_em']}): {' '.join(f'{x:02d}' for x in r['aposta_modelo'])}")
            return 0

    p = probabilities(spec)
    rec = make_record(alvo, a.dezenas, spec, p, datetime.now(TZ))
    registro.append(rec)

    fmt = lambda b: " ".join(f"{x:02d}" for x in b)  # noqa: E731
    pct = lambda x: f"{x:.1%}".replace(".", ",")  # noqa: E731
    print(f"Palpite para o concurso {alvo} (modelo {spec['name']}, treinado nos concursos 1–{TRAIN_LAST})\n")
    print(f"  Modelo:     {fmt(rec['aposta_modelo'])}")
    print("              " + "  ".join(pct(p[x - 1]) for x in rec["aposta_modelo"]))
    print(f"  Aleatória:  {fmt(rec['aposta_aleatoria'])}   (grupo de controle)\n")
    print(f"O modelo dá às 60 dezenas de {pct(p.min())} a {pct(p.max())} "
          "(sorteio justo: 10,0% para todas).")
    print("Se o sorteio for justo, a chance de acertar é a mesma das duas apostas; o registro serve")
    print("para medir, com o tempo, se o modelo chega mais perto do que o acaso.\n")
    print(f"Registrado em {registro.PATH.relative_to(data.ROOT)} às {rec['criado_em']}.")
    print("Faça commit do arquivo antes do sorteio. Depois: make atualizar (explorer) e python -m megalearn.conferir")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
