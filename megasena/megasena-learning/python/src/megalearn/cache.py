"""Cache das pontuações do walk-forward por histórico sintético.

A avaliação (Go `eval`) é o custo do treino; gerar os históricos é quase de graça.
Por isso o que se guarda é a pontuação de cada histórico, num arquivo por
(histórico sintético × modelo × recortes × binário Go):

    data/cache/scores/<chave>.json  →  {"chave": {...}, "scores": [um por histórico]}

- mesma chave e históricos suficientes: reaproveita;
- mais históricos pedidos: avalia só os que faltam (`first` no Go) e acrescenta;
- modelo, recortes ou cenário diferentes: a chave muda e recalcula;
- binário Go diferente (qualquer mudança no Go, por exemplo uma variante nova): reavalia
  os SAMPLE primeiros históricos; se saírem idênticos, o código daquele modelo e do
  gerador não mudou e o cache segue valendo; se não, é descartado.

Os concursos reais não passam por aqui: são um histórico só, sempre recalculado.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from . import golearn, synth
from .data import ROOT

CACHE_DIR = ROOT / "data" / "cache" / "scores"
SAMPLE = 3


def key(history: dict, spec: dict, segments: dict) -> dict:
    return {"historico": history, "modelo": spec, "recortes": segments}


def _file(k: dict) -> Path:
    h = hashlib.sha256(json.dumps(k, sort_keys=True).encode()).hexdigest()[:24]
    return CACHE_DIR / f"{h}.json"


def load(k: dict) -> tuple[list[dict], str | None]:
    """Pontuações guardadas e o hash do binário que as calculou."""
    f = _file(k)
    if not f.exists():
        return [], None
    d = json.loads(f.read_text())
    return (d["scores"], d.get("megalearn")) if d.get("chave") == k else ([], None)


def save(k: dict, scores: list[dict]) -> None:
    f = _file(k)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps({"chave": k, "megalearn": synth.binary_hash(), "scores": scores}))
    tmp.replace(f)  # nunca deixa um cache pela metade


def verify(path: Path, draws: int, spec: dict, segments: dict, cached: list[dict], workers: int) -> bool:
    """Reavalia os primeiros históricos com o binário atual e compara com o cache."""
    k = min(SAMPLE, len(cached))
    res = golearn.evaluate({"input": str(path), "draws": draws, "histories": k, "models": [spec],
                            "workers": workers, "segments": segments})["scores"][spec["name"]]
    return res == cached[:k]


def scores(path: Path, histories: int, draws: int, specs: list[dict], segments: dict,
           workers: int, stats: dict | None = None) -> dict[str, list[dict]]:
    """Pontuações dos `histories` primeiros históricos de `path`, por modelo."""
    hist = synth.read_key(path)
    out, todo = {}, {}
    for spec in specs:
        k = key(hist, spec, segments)
        cached, made_by = load(k)
        if cached and made_by != synth.binary_hash():
            if verify(path, draws, spec, segments, cached, workers):
                save(k, cached)  # mesmo resultado com o binário novo: passa a valer para ele
                if stats is not None:
                    stats["conferidos"] = stats.get("conferidos", 0) + min(SAMPLE, len(cached))
            else:
                cached = []
        if len(cached) >= histories:
            out[spec["name"]] = cached[:histories]
        else:
            todo.setdefault(len(cached), []).append((spec, k, cached))
        if stats is not None:
            stats["reaproveitados"] = stats.get("reaproveitados", 0) + min(len(cached), histories)
            stats["avaliados"] = stats.get("avaliados", 0) + max(0, histories - len(cached))
    for first, group in todo.items():
        cfg = {"input": str(path), "draws": draws, "histories": histories,
               "models": [g[0] for g in group], "workers": workers, "segments": segments}
        if first:
            cfg["first"] = first
        res = golearn.evaluate(cfg)["scores"]
        for spec, k, cached in group:
            full = cached + res[spec["name"]]
            save(k, full)
            out[spec["name"]] = full
    return out
