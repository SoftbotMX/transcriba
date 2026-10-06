from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def staging(parent: Path) -> Iterator[Path]:
    """Carpeta temporal privada (0700) dentro de `parent`, en el mismo disco que el destino.

    Los archivos se escriben aquí y se publican con `publish`. Al ser privada, nadie puede
    cambiar el temporal por un symlink a media escritura; los archivos nacen con los permisos
    normales del umask (sin tocar el umask del proceso), y lo que sobre se borra al salir.
    """
    with tempfile.TemporaryDirectory(dir=Path(parent).resolve(), prefix=".transcriba-") as d:
        yield Path(d)


def publish(tmp: Path, dest: Path, *, overwrite: bool) -> None:
    """Mueve `tmp` a `dest`. Sin `overwrite` es atómico y no pisa: si `dest` ya existe
    (aunque sea un symlink roto) lanza FileExistsError."""
    if overwrite:
        os.replace(tmp, dest)
        return
    try:
        os.link(tmp, dest)  # falla si dest existe, sin ventana de carrera
    except FileExistsError:
        raise
    except OSError:
        # Discos sin hard links (exFAT/FAT): mejor esfuerzo.
        if os.path.lexists(dest):
            raise FileExistsError(dest) from None
        os.replace(tmp, dest)
