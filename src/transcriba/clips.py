from __future__ import annotations

import functools
import math
import os
import re
import shutil
import subprocess
import warnings
from pathlib import Path

from ._fs import publish, staging
from .errors import (
    ClipError,
    ClipExistsError,
    FFmpegNotFoundError,
    InputNotFoundError,
    InvalidRangeError,
    InvalidTimeError,
)

# [[HH:]MM:]SS[.fracción|,fracción]
_TIME = re.compile(r"(?:(?:(\d+):)?(\d+):)?(\d+)(?:[.,](\d+))?")


def parse_time(text: str) -> float:
    """'83', '1:23.5', '01:02:03,250' → segundos."""
    m = _TIME.fullmatch(text.strip())
    if not m:
        raise InvalidTimeError(
            f"Tiempo inválido: {text!r}. Usa SS, MM:SS o HH:MM:SS, con milésimas opcionales (1:23.5)."
        )
    hours, minutes, seconds, frac = m.groups()
    h = int(hours) if hours else 0
    mi = int(minutes) if minutes else 0
    s = int(seconds)
    if (minutes is not None and s >= 60) or (hours is not None and mi >= 60):
        raise InvalidTimeError(f"Tiempo inválido: {text!r}. Minutos y segundos van de 00 a 59.")
    return h * 3600 + mi * 60 + s + (float(f"0.{frac}") if frac else 0.0)


def _label(seconds: float) -> str:
    """Tiempo para nombres de archivo: 01m23s, 01m23.5s, 1h02m03s."""
    ms_total = round(seconds * 1000)
    h, rem = divmod(ms_total, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    sec = f"{s:02d}" + (f".{ms:03d}".rstrip("0") if ms else "")
    return (f"{h}h" if h else "") + f"{m:02d}m{sec}s"


_EXACT = [
    "-map", "0:v:0?", "-map", "0:a:0?",
    # libx264 + yuv420p exige dimensiones pares
    "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
    "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
    "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
]
# Sin pistas de datos: los metadatos de iPhone/drones (mebx, djmd) no siempre se pueden copiar.
# -write_tmcd 0: el muxer MOV/MP4 no regenera la pista de timecode desde los metadatos.
_FAST = ["-map", "0", "-map", "-0:d", "-c", "copy", "-ignore_unknown", "-write_tmcd", "0",
         "-avoid_negative_ts", "make_zero"]


@functools.lru_cache(maxsize=None)
def _has_encoder(ffmpeg: str, name: str) -> bool:
    proc = subprocess.run([ffmpeg, "-hide_banner", "-encoders"], capture_output=True, text=True)
    return any(line.split()[1:2] == [name] for line in proc.stdout.splitlines() if line.strip())


def _probe_duration(src: Path, ffprobe: str) -> float:
    proc = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", str(src.resolve())],
        capture_output=True, text=True,
    )
    try:
        return float(proc.stdout.strip())
    except ValueError:
        raise ClipError(f"No se pudo leer la duración de {src}: ¿es un video o audio válido?") from None


def cut(
    path: str | Path,
    start: float,
    end: float,
    output: str | Path | None = None,
    exact: bool = True,
    force: bool = False,
) -> Path:
    """Corta [start, end] segundos de `path` y devuelve la ruta del clip.

    `exact=True` re-codifica (H.264/AAC en .mp4, preciso al cuadro); `exact=False` copia sin
    re-codificar (inmediato, conserva el formato, puede arrancar en el keyframe anterior).
    """
    return _cut(path, start, end, output=output, out_dir=None, exact=exact, force=force)


def _cut(
    path: str | Path,
    start: float,
    end: float,
    *,
    output: str | Path | None,
    out_dir: Path | None,
    exact: bool,
    force: bool,
) -> Path:
    src = Path(path)
    if not src.is_file():
        raise InputNotFoundError(f"No existe el archivo: {src}")
    if not (math.isfinite(start) and math.isfinite(end)) or start < 0 or end <= start:
        raise InvalidRangeError(
            f"Rango inválido {start:g}–{end:g} s: el inicio debe ser ≥ 0 y menor que el fin."
        )
    ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if ffmpeg is None or ffprobe is None:
        raise FFmpegNotFoundError(
            "No se encontró ffmpeg/ffprobe en el PATH. Instálalo: `brew install ffmpeg` (macOS) "
            "o `apt install ffmpeg` (Linux)."
        )

    total = _probe_duration(src, ffprobe)
    if start >= total:
        raise InvalidRangeError(
            f"El inicio ({start:.2f} s) está fuera del video, que dura {total:.2f} s."
        )
    if end > total:
        warnings.warn(
            f"El fin ({end:.2f} s) pasa la duración del video ({total:.2f} s); se recorta.",
            stacklevel=3,
        )
        end = total

    if output is not None:
        dest = Path(output)
    else:
        ext = ".mp4" if exact else src.suffix
        dest = (out_dir or src.parent) / f"{src.stem}_{_label(start)}-{_label(end)}{ext}"

    if not dest.suffix:
        raise ClipError(f"La salida {dest} necesita extensión (p. ej. .mp4) para saber el formato.")
    if dest.exists() and os.path.samefile(dest, src):
        raise ClipExistsError(f"La salida {dest} es el propio archivo de entrada; elige otra ruta.")
    if dest.is_dir():
        raise ClipExistsError(f"La salida {dest} es una carpeta; indica un archivo.")
    if os.path.lexists(dest) and not force:
        raise ClipExistsError(f"Ya existe {dest}; usa force=True (o --force) para sobrescribirlo.")
    if exact and not _has_encoder(ffmpeg, "libx264"):
        raise ClipError(
            "Este ffmpeg no tiene el codificador libx264 para el corte exacto. "
            "Usa el modo rápido (exact=False / --rapido) o instala un ffmpeg con libx264."
        )

    # Ruta absoluta para ffmpeg/ffprobe: un nombre relativo que empieza con "-" se toma como
    # opción, y uno con ":" (p. ej. "zoom-10:30.mp4") como protocolo.
    src_arg = str(src.resolve())
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with staging(dest.parent) as stage:
            tmp = stage / f"clip{dest.suffix}"
            cmd = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                   "-ss", f"{start:.3f}", "-i", src_arg, "-t", f"{end - start:.3f}",
                   *(_EXACT if exact else _FAST), str(tmp)]
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True)
            except OSError as e:
                raise ClipError(f"No se pudo ejecutar ffmpeg ({ffmpeg}): {e}") from e
            if proc.returncode != 0:
                tail = "\n".join(proc.stderr.strip().splitlines()[-5:])
                raise ClipError(f"ffmpeg no pudo cortar {src} ({start:.2f}–{end:.2f} s): {tail}")
            try:
                publish(tmp, dest, overwrite=force)
            except FileExistsError:
                raise ClipExistsError(
                    f"Ya existe {dest} (se creó mientras se cortaba); usa force=True (o --force) "
                    "para sobrescribirlo."
                ) from None
    except OSError as e:
        raise ClipError(f"No se pudo preparar o publicar el clip {dest}: {e}") from e
    return dest
