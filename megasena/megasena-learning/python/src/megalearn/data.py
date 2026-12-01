"""Históricos em arquivo binário: uint64 little-endian, uma bitmask por concurso.

Formato compartilhado com o Go (go/SCHEMA.md). A leitura usa memmap, então um
arquivo de milhares de históricos não é carregado inteiro na RAM.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from megasena import io

ROOT = Path(__file__).resolve().parents[3]
SYNTH_DIR = ROOT / "data" / "synth"
LAST_SEEN = 3091  # concursos 3092–3541 reservados ao teste de H1 (explorer)


def to_masks(d: np.ndarray) -> np.ndarray:
    """Matriz N×6 de dezenas 1..60 → vetor de bitmasks uint64."""
    bits = np.left_shift(np.uint64(1), (np.asarray(d) - 1).astype(np.uint64))
    return np.bitwise_or.reduce(bits, axis=1)


def presence(masks: np.ndarray) -> np.ndarray:
    """Bitmasks → indicadoras N×60 (uint8)."""
    shifts = np.arange(60, dtype=np.uint64)
    return ((np.asarray(masks, dtype=np.uint64)[:, None] >> shifts) & np.uint64(1)).astype(np.uint8)


def real_draws(last: int = LAST_SEEN) -> np.ndarray:
    """Concursos reais 1..last (N×6). Por padrão para no 3091, como o explorer."""
    df = io.load_clean()
    return io.draws(df[df["Concurso"] <= last])


def write(path: Path, masks: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.asarray(masks, dtype="<u8").tofile(path)
    return path


def read(path: Path, draws: int) -> np.ndarray:
    """memmap histories × draws (somente leitura)."""
    m = np.memmap(path, dtype="<u8", mode="r")
    return m.reshape(-1, draws)
