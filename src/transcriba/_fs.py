from __future__ import annotations

import os
from pathlib import Path


def publish(tmp: Path, dest: Path) -> None:
    """Renombra un temporal de `mkstemp` a su destino con permisos normales.

    `mkstemp` crea el archivo 0600; sin esto, clips y transcripciones quedarían ilegibles
    para otros usuarios (p. ej. el servidor web de un VPS).
    """
    umask = os.umask(0)
    os.umask(umask)
    os.chmod(tmp, 0o666 & ~umask)
    os.replace(tmp, dest)
