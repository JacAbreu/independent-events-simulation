"""Até que concurso as análises vão.

Dois modos:
  - "h1" (padrão): concursos 1–3091. Os concursos 3092–3541 ficam reservados para o
    teste confirmatório de H1 (reports/hipoteses.md), que roda em `megasena.h1`.
  - "tudo": concursos 1 até o último nos dados. Inclui os concursos reservados; olhar
    a frequência das dezenas neles antes do teste o compromete (ver o aviso).

O modo vem da opção `--tudo` de cada comando ou da variável de ambiente
MEGASENA_PERIODO=tudo (usada pelo `make ... PERIODO=tudo`). Os relatórios das
etapas 3 e 4 não mudam com o modo: eles registram o que foi visto até o 3091.
"""

from __future__ import annotations

import functools
import os

from . import io

H1_SEEN = 3091            # último concurso visto quando H1 foi formulada
H1_B = (3092, 3541)       # trecho B do teste prospectivo (M = 450)
SPLIT = 1545              # metades: 1–1545 | 1546–último

_mode = "tudo" if os.environ.get("MEGASENA_PERIODO", "").strip().lower() == "tudo" else "h1"

AVISO = ("ATENÇÃO: modo --tudo. Inclui concursos reservados ao teste de H1 ({a}–{b}); "
         "olhar a frequência das dezenas neles antes do teste o compromete.")


def usar_tudo(on: bool = True) -> None:
    global _mode
    _mode = "tudo" if on else "h1"


def tudo() -> bool:
    return _mode == "tudo"


@functools.lru_cache(maxsize=1)
def _last_in_data() -> int:
    return int(io.load_clean()["Concurso"].max())


def ultimo() -> int:
    """Último concurso que as análises usam."""
    return _last_in_data() if tudo() else H1_SEEN


def filtrar(df):
    """Só os concursos 1..ultimo()."""
    return df[df["Concurso"] <= ultimo()]


def rotulo() -> str:
    return f"concursos 1–{ultimo()}"


def aviso() -> str | None:
    """Aviso para o topo da saída no modo tudo, se ele de fato incluir concursos reservados."""
    if tudo() and ultimo() > H1_SEEN:
        return AVISO.format(a=H1_B[0], b=min(ultimo(), H1_B[1]))
    return None


def add_argument(ap) -> None:
    ap.add_argument("--tudo", action="store_true",
                    help=f"usa todos os concursos, até o último (padrão: 1–{H1_SEEN}, sem os reservados a H1)")


def apply(args) -> None:
    """Liga o modo tudo se a opção foi dada e mostra o aviso."""
    if getattr(args, "tudo", False):
        usar_tudo()
    msg = aviso()
    if msg:
        print(msg + "\n")
