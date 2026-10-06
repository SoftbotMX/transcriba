# Cortar clips Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Agregar a `transcriba` el corte de clips por tiempos: `cut()`/`parse_time()` en la librería y `transcriba cortar` en la CLI.

**Architecture:** Módulo nuevo `clips.py` independiente de los backends: valida, consulta la duración con ffprobe, corre ffmpeg hacia un temporal único y lo renombra. La CLI despacha el subcomando `cortar` antes del parser actual, sin tocar la transcripción.

**Tech Stack:** Python 3.12, ffmpeg/ffprobe (libx264 + aac para modo exacto), pytest.

**Spec:** `docs/superpowers/specs/2026-10-06-cortar-clips-design.md` (y el spec base `docs/superpowers/specs/2026-10-06-transcriba-design.md`).

## Global Constraints

- Raíz: `/Users/gvaldez/Desktop/Softbot/Proyectos/transcriba`, rama `feature/cortar-clips`. `.git` y `.venv` son `.nosync`; no recrearlos.
- Correr todo con `uv run` (`uv run pytest -q`).
- Toda falla esperable lanza `TranscribaError` o subclase, con mensaje en español accionable.
- `clips.py` no importa nada de `backends` ni de numpy.
- Tiempos de la librería en segundos `float`; los strings `INICIO-FIN` solo existen en la CLI.
- Nunca se sobrescribe el archivo de entrada, ni con `force`.
- `transcriba VIDEO` (sin subcomando) se comporta exactamente igual que hoy: los tests existentes de `tests/test_cli.py` deben seguir verdes sin cambios.
- Cada commit termina con:
  ```
  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
  Claude-Session: https://claude.ai/code/session_01U6Gk6KEC2qxgRts1TursoZ
  ```

## Review Focus

1. Video con dimensiones impares (p. ej. 63×63) en modo exacto → libx264 con yuv420p rechaza dimensiones impares; se espera que el clip salga igual (filtro de escala a pares). Test en Task 2.
2. `output` sin extensión → ffmpeg no puede inferir el formato; se espera `ClipError` claro y sin temporales sobrantes. Test en Task 2.
3. Nombres con espacios y ñ (`Entrevista ñandú.mp4`) → el clip sale con nombre derivado correcto. Test en Task 2.
4. Entrada solo de audio (`.m4a`) en modo exacto → clip `.mp4` con su pista de audio, sin error por falta de video. Test en Task 2.
5. Tiempos con fracción en el nombre por defecto (`83.5` → `01m23.5s`) y ≥ 1 h (`1h02m03s`). Test en Task 1.

---

### Task 1: `parse_time`, errores nuevos y etiqueta de tiempo

**Files:**
- Create: `src/transcriba/clips.py`
- Modify: `src/transcriba/errors.py`
- Test: `tests/test_clips.py`

**Interfaces:**
- Produces:
  - `transcriba.errors`: `InvalidTimeError`, `InvalidRangeError`, `ClipExistsError`, `ClipError` (todas heredan de `TranscribaError`).
  - `transcriba.clips.parse_time(text: str) -> float`
  - `transcriba.clips._label(seconds: float) -> str` (`83.5` → `"01m23.5s"`, `3723` → `"1h02m03s"`, `0` → `"00m00s"`)

- [ ] **Step 1: Escribir tests (fallan)**

`tests/test_clips.py`:
```python
import pytest

from transcriba import clips
from transcriba.errors import InvalidTimeError, TranscribaError


@pytest.mark.parametrize(
    "text, expected",
    [
        ("83", 83.0),
        ("0", 0.0),
        ("1:23", 83.0),
        ("1:23.5", 83.5),
        ("01:23,250", 83.25),
        ("1:02:03", 3723.0),
        ("01:02:03,250", 3723.25),
        (" 5 ", 5.0),
        ("90:00", 5400.0),
    ],
)
def test_parse_time_valid(text, expected):
    assert clips.parse_time(text) == pytest.approx(expected)


@pytest.mark.parametrize("text", ["", "abc", "-5", "1:2:3:4", "1:75", "1:60:00", "1.2.3", "1:", ":30"])
def test_parse_time_invalid(text):
    with pytest.raises(InvalidTimeError, match="Tiempo inválido"):
        clips.parse_time(text)


def test_new_errors_are_transcriba_errors():
    from transcriba import errors

    for name in ("InvalidTimeError", "InvalidRangeError", "ClipExistsError", "ClipError"):
        assert issubclass(getattr(errors, name), TranscribaError)


@pytest.mark.parametrize(
    "seconds, label",
    [(0, "00m00s"), (83, "01m23s"), (83.5, "01m23.5s"), (83.25, "01m23.25s"), (3723, "1h02m03s"), (59.9996, "01m00s")],
)
def test_label(seconds, label):
    assert clips._label(seconds) == label
```

- [ ] **Step 2: Correr y verificar que fallan**

Run: `uv run pytest tests/test_clips.py -q`
Expected: ERROR `ImportError: cannot import name 'clips'`.

- [ ] **Step 3: Implementar**

Agregar al final de `src/transcriba/errors.py`:
```python


class InvalidTimeError(TranscribaError):
    pass


class InvalidRangeError(TranscribaError):
    pass


class ClipExistsError(TranscribaError):
    pass


class ClipError(TranscribaError):
    pass
```

`src/transcriba/clips.py`:
```python
from __future__ import annotations

import re

from .errors import InvalidTimeError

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
```

- [ ] **Step 4: Correr y verificar que pasan**

Run: `uv run pytest tests/test_clips.py -q`
Expected: 25 passed (9 válidos + 9 inválidos + 1 errores + 6 etiquetas).

- [ ] **Step 5: Commit**

```bash
git add src/transcriba/clips.py src/transcriba/errors.py tests/test_clips.py
git commit -m "feat: parse_time y errores para corte de clips"
```

---

### Task 2: `cut()`

**Files:**
- Modify: `src/transcriba/clips.py`, `src/transcriba/__init__.py`
- Test: `tests/test_clips.py`

**Interfaces:**
- Consumes: `parse_time`, `_label`, errores de Task 1; `InputNotFoundError`, `FFmpegNotFoundError` de `transcriba.errors`; fixture `make_media(name, *, audio=True, seconds=1.0)` y marcador `requires_ffmpeg` de `tests/conftest.py`.
- Produces:
  - `transcriba.clips.cut(path: str | Path, start: float, end: float, output: str | Path | None = None, exact: bool = True, force: bool = False) -> Path`
  - `transcriba.clips._cut(path, start, end, *, output, out_dir, exact, force) -> Path` — igual que `cut` pero con `out_dir: Path | None` (nombre por defecto dentro de esa carpeta). Lo usa la CLI (Task 3).
  - `transcriba.clips._has_encoder(ffmpeg: str, name: str) -> bool`
  - `transcriba.cut`, `transcriba.parse_time` exportados en `__all__`.

- [ ] **Step 1: Escribir tests (fallan)**

Agregar a `tests/test_clips.py`:
```python
import subprocess
import warnings
from pathlib import Path

from transcriba.errors import ClipError, ClipExistsError, InputNotFoundError, InvalidRangeError
from tests.conftest import requires_ffmpeg


def probe(path, entry="format=duration"):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", entry, "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout.split()
    return out


def duration(path):
    return float(probe(path)[0])


def leftovers(folder):
    return [p.name for p in Path(folder).iterdir() if p.name.startswith(".")]


@requires_ffmpeg
def test_exact_cut_has_requested_duration_and_default_name(make_media):
    src = make_media("v.mp4", seconds=4.0)
    clip = clips.cut(src, start=1.0, end=2.5)
    assert clip == src.with_name("v_00m01s-00m02.5s.mp4")
    assert duration(clip) == pytest.approx(1.5, abs=0.1)
    assert "h264" in probe(clip, "stream=codec_name")


@requires_ffmpeg
def test_fast_cut_keeps_container_and_is_close(make_media):
    src = make_media("v.mkv", seconds=4.0)
    clip = clips.cut(src, start=1.0, end=2.5, exact=False)
    assert clip.suffix == ".mkv"
    assert 0 < duration(clip) <= 1.5 + 2.0


@requires_ffmpeg
def test_explicit_output_creates_folders(make_media, tmp_path):
    src = make_media("v.mp4", seconds=4.0)
    dest = tmp_path / "nota-123" / "clips" / "cita.mp4"
    assert clips.cut(src, 0.5, 1.5, output=dest) == dest
    assert dest.is_file()


@requires_ffmpeg
def test_name_with_spaces_and_accents(make_media):
    src = make_media("Entrevista ñandú.mp4", seconds=4.0)
    clip = clips.cut(src, 1, 2)
    assert clip.name == "Entrevista ñandú_00m01s-00m02s.mp4"
    assert clip.is_file()


@pytest.mark.parametrize("start, end", [(-1, 2), (2, 2), (3, 1)])
def test_invalid_range(tmp_path, start, end):
    f = tmp_path / "v.mp4"
    f.write_bytes(b"x")
    with pytest.raises(InvalidRangeError):
        clips.cut(f, start, end)


def test_missing_input(tmp_path):
    with pytest.raises(InputNotFoundError):
        clips.cut(tmp_path / "nada.mp4", 0, 1)


@requires_ffmpeg
def test_start_beyond_video_is_error(make_media):
    src = make_media("v.mp4", seconds=4.0)
    with pytest.raises(InvalidRangeError, match="fuera del video"):
        clips.cut(src, 10, 12)


@requires_ffmpeg
def test_end_beyond_video_is_clipped_with_warning(make_media):
    src = make_media("v.mp4", seconds=4.0)
    with pytest.warns(UserWarning, match="se recorta"):
        clip = clips.cut(src, 3, 10)
    assert duration(clip) == pytest.approx(1.0, abs=0.15)


@requires_ffmpeg
def test_existing_clip_needs_force(make_media):
    src = make_media("v.mp4", seconds=4.0)
    clip = clips.cut(src, 1, 2)
    with pytest.raises(ClipExistsError, match="force"):
        clips.cut(src, 1, 2)
    clip.write_bytes(b"viejo")
    assert clips.cut(src, 1, 2, force=True) == clip
    assert clip.stat().st_size > 100


@requires_ffmpeg
@pytest.mark.parametrize("force", [False, True])
def test_never_overwrites_the_input(make_media, force):
    src = make_media("v.mp4", seconds=4.0)
    before = src.read_bytes()
    with pytest.raises(ClipExistsError, match="entrada"):
        clips.cut(src, 1, 2, output=src, force=force)
    assert src.read_bytes() == before


@requires_ffmpeg
def test_output_without_extension_is_clear_error(make_media, tmp_path):
    src = make_media("v.mp4", seconds=4.0)
    with pytest.raises(ClipError, match="extensión"):
        clips.cut(src, 1, 2, output=tmp_path / "sin_extension")
    assert leftovers(tmp_path) == []


@requires_ffmpeg
def test_ffmpeg_failure_leaves_no_temp(make_media, monkeypatch):
    src = make_media("v.mp4", seconds=4.0)
    real_run = subprocess.run

    def fake_run(cmd, *args, **kwargs):
        if Path(cmd[0]).name == "ffmpeg" and "-ss" in cmd:
            return subprocess.CompletedProcess(cmd, 1, "", "Error while decoding\nboom")
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(clips.subprocess, "run", fake_run)
    with pytest.raises(ClipError, match="boom"):
        clips.cut(src, 1, 2)
    assert leftovers(src.parent) == []
    assert not src.with_name("v_00m01s-00m02s.mp4").exists()


@requires_ffmpeg
def test_not_a_video_is_clip_error(tmp_path):
    f = tmp_path / "falso.mp4"
    f.write_text("no soy video")
    with pytest.raises(ClipError, match="duración"):
        clips.cut(f, 0, 1)


@requires_ffmpeg
def test_missing_libx264_suggests_fast_mode(make_media, monkeypatch):
    src = make_media("v.mp4", seconds=4.0)
    monkeypatch.setattr(clips, "_has_encoder", lambda ffmpeg, name: False)
    with pytest.raises(ClipError, match="--rapido"):
        clips.cut(src, 1, 2)


@requires_ffmpeg
def test_odd_dimensions_exact_mode(tmp_path):
    src = tmp_path / "impar.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi",
                    "-i", "testsrc=size=63x63:rate=10:duration=3", "-c:v", "mpeg4", str(src)], check=True)
    clip = clips.cut(src, 0.5, 1.5)
    assert clip.is_file()
    assert duration(clip) == pytest.approx(1.0, abs=0.15)


@requires_ffmpeg
def test_audio_only_exact_mode(tmp_path):
    src = tmp_path / "nota.m4a"
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi",
                    "-i", "sine=frequency=440:duration=3", "-c:a", "aac", str(src)], check=True)
    clip = clips.cut(src, 0.5, 1.5)
    assert clip.suffix == ".mp4"
    assert probe(clip, "stream=codec_type") == ["audio"]


def test_public_exports():
    import transcriba

    assert {"cut", "parse_time"} <= set(transcriba.__all__)
```

- [ ] **Step 2: Correr y verificar que fallan**

Run: `uv run pytest tests/test_clips.py -q`
Expected: los tests nuevos fallan con `AttributeError: module 'transcriba.clips' has no attribute 'cut'` (y `test_public_exports` por `__all__`); los 25 de Task 1 siguen verdes.

- [ ] **Step 3: Implementar**

En `src/transcriba/clips.py`, reemplazar los imports por:
```python
from __future__ import annotations

import functools
import os
import re
import shutil
import subprocess
import tempfile
import warnings
from pathlib import Path

from .errors import (
    ClipError,
    ClipExistsError,
    FFmpegNotFoundError,
    InputNotFoundError,
    InvalidRangeError,
    InvalidTimeError,
)
```

Y agregar al final:
```python
_EXACT = [
    "-map", "0:v:0?", "-map", "0:a:0?",
    # libx264 + yuv420p exige dimensiones pares
    "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
    "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
    "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
]
_FAST = ["-map", "0", "-c", "copy", "-avoid_negative_ts", "make_zero"]


@functools.lru_cache(maxsize=None)
def _has_encoder(ffmpeg: str, name: str) -> bool:
    proc = subprocess.run([ffmpeg, "-hide_banner", "-encoders"], capture_output=True, text=True)
    return any(line.split()[1:2] == [name] for line in proc.stdout.splitlines() if line.strip())


def _probe_duration(src: Path, ffprobe: str) -> float:
    proc = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", str(src)],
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
    if start < 0 or end <= start:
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
    if dest.exists() and not force:
        raise ClipExistsError(f"Ya existe {dest}; usa force=True (o --force) para sobrescribirlo.")
    if exact and not _has_encoder(ffmpeg, "libx264"):
        raise ClipError(
            "Este ffmpeg no tiene el codificador libx264 para el corte exacto. "
            "Usa el modo rápido (exact=False / --rapido) o instala un ffmpeg con libx264."
        )

    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.stem}.", suffix=dest.suffix)
        os.close(fd)
    except OSError as e:
        raise ClipError(f"No se pudo preparar la salida {dest}: {e}") from e
    tmp = Path(name)
    cmd = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
           "-ss", f"{start:.3f}", "-i", str(src), "-t", f"{end - start:.3f}",
           *(_EXACT if exact else _FAST), str(tmp)]
    try:
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True)
        except OSError as e:
            raise ClipError(f"No se pudo ejecutar ffmpeg ({ffmpeg}): {e}") from e
        if proc.returncode != 0:
            tail = "\n".join(proc.stderr.strip().splitlines()[-5:])
            raise ClipError(f"ffmpeg no pudo cortar {src} ({start:.2f}–{end:.2f} s): {tail}")
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)
    return dest
```

`src/transcriba/__init__.py`:
```python
"""Transcripción local de videos y audios con Whisper."""

from .clips import cut, parse_time
from .core import transcribe
from .errors import TranscribaError
from .models import Segment, Transcript

__all__ = ["transcribe", "Transcript", "Segment", "TranscribaError", "cut", "parse_time"]
```

- [ ] **Step 4: Correr y verificar que pasan**

Run: `uv run pytest -q`
Expected: toda la suite verde (62 previos + 25 de Task 1 + 20 nuevos = 107; los parametrizados cuentan por caso).

- [ ] **Step 5: Commit**

```bash
git add src/transcriba/clips.py src/transcriba/__init__.py tests/test_clips.py
git commit -m "feat: cut() corta clips por tiempos, modo exacto y rápido"
```

---

### Task 3: subcomando `transcriba cortar` y docs

**Files:**
- Modify: `src/transcriba/cli.py`, `README.md`, `AGENTS.md`
- Test: `tests/test_cli_cortar.py`

**Interfaces:**
- Consumes: `clips._cut(path, start, end, *, output, out_dir, exact, force) -> Path`, `parse_time` (Task 2/1); `InvalidTimeError`, `TranscribaError`.
- Produces: `cli.main(["cortar", VIDEO, RANGO..., "--rapido", "--out", DIR, "--force"]) -> int` (0 todo bien, 1 algún rango falló, 2 uso inválido vía argparse, 130 Ctrl-C).

- [ ] **Step 1: Escribir tests (fallan)**

`tests/test_cli_cortar.py`:
```python
import pytest

from transcriba import cli
from tests.conftest import requires_ffmpeg

pytestmark = requires_ffmpeg


def test_two_ranges_make_two_clips(make_media):
    src = make_media("v.mp4", seconds=4.0)
    assert cli.main(["cortar", str(src), "0:01-0:02", "2-3.5"]) == 0
    assert src.with_name("v_00m01s-00m02s.mp4").is_file()
    assert src.with_name("v_00m02s-00m03.5s.mp4").is_file()


def test_bad_range_does_not_stop_the_rest(make_media, capsys):
    src = make_media("v.mp4", seconds=4.0)
    assert cli.main(["cortar", str(src), "10-12", "1-2"]) == 1
    assert src.with_name("v_00m01s-00m02s.mp4").is_file()
    assert "fuera del video" in capsys.readouterr().err


@pytest.mark.parametrize("rango", ["1:75-2:00", "abc", "1-2-3", "5"])
def test_malformed_range_is_usage_error_and_cuts_nothing(make_media, rango):
    src = make_media("v.mp4", seconds=4.0)
    with pytest.raises(SystemExit) as e:
        cli.main(["cortar", str(src), "1-2", rango])
    assert e.value.code == 2
    assert sorted(p.name for p in src.parent.iterdir()) == ["v.mp4"]


def test_out_dir_and_fast_mode_keep_container(make_media, tmp_path):
    src = make_media("v.mkv", seconds=4.0)
    out = tmp_path / "clips"
    assert cli.main(["cortar", str(src), "1-2", "--rapido", "--out", str(out)]) == 0
    assert (out / "v_00m01s-00m02s.mkv").is_file()


def test_existing_clip_needs_force(make_media):
    src = make_media("v.mp4", seconds=4.0)
    assert cli.main(["cortar", str(src), "1-2"]) == 0
    assert cli.main(["cortar", str(src), "1-2"]) == 1
    assert cli.main(["cortar", str(src), "1-2", "--force"]) == 0


def test_end_beyond_video_warns_and_succeeds(make_media, capsys):
    src = make_media("v.mp4", seconds=4.0)
    assert cli.main(["cortar", str(src), "3-10"]) == 0
    assert "se recorta" in capsys.readouterr().err


def test_interrupt_exits_130(make_media, monkeypatch, capsys):
    src = make_media("v.mp4", seconds=4.0)

    def boom(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli.clips, "_cut", boom)
    assert cli.main(["cortar", str(src), "1-2"]) == 130
    assert "Interrumpido" in capsys.readouterr().err
```

- [ ] **Step 2: Correr y verificar que fallan**

Run: `uv run pytest tests/test_cli_cortar.py -q`
Expected: FAIL — sin el dispatch, `cortar` se toma como un archivo inexistente (exit 1 y `AttributeError` por `cli.clips`).

- [ ] **Step 3: Implementar**

En `src/transcriba/cli.py`:

1. Imports: agregar `import warnings` junto a los demás `import` de la stdlib, y después de `from .backends import MODELS`:
```python
from . import clips
from .errors import InvalidTimeError
```
(mantener la línea existente `from .errors import BackendNotInstalledError, TranscribaError`).

2. Antes de `def main(`, agregar:
```python
def _range(value: str) -> tuple[float, float]:
    parts = value.split("-")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(
            f"rango inválido: {value!r}. Usa INICIO-FIN, p. ej. 01:23-02:10."
        )
    try:
        return clips.parse_time(parts[0]), clips.parse_time(parts[1])
    except InvalidTimeError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def _main_cortar(argv: list[str]) -> int:
    p = argparse.ArgumentParser(
        prog="transcriba cortar", description="Corta segmentos de un video por tiempos."
    )
    p.add_argument("video", type=Path)
    p.add_argument("rangos", nargs="+", type=_range, metavar="RANGO",
                   help="INICIO-FIN, p. ej. 01:23-02:10 o 83-130.5")
    p.add_argument("--rapido", action="store_true",
                   help="copia sin re-codificar: inmediato, pero puede arrancar en el keyframe anterior")
    p.add_argument("--out", type=Path, help="carpeta para los clips (default: junto al video)")
    p.add_argument("--force", action="store_true", help="sobrescribir clips existentes")
    args = p.parse_args(argv)

    errors = 0
    total = len(args.rangos)
    try:
        for i, (start, end) in enumerate(args.rangos, 1):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                try:
                    clip = clips._cut(args.video, start, end, output=None, out_dir=args.out,
                                      exact=not args.rapido, force=args.force)
                except TranscribaError as e:
                    _err(f"[{i}/{total}] ✗ {e}")
                    errors += 1
                    continue
            for w in caught:
                _err(f"[{i}/{total}] ⚠ {w.message}")
            print(f"[{i}/{total}] ✓ {clip}", flush=True)
    except KeyboardInterrupt:
        _err("\nInterrumpido.")
        return 130
    return 1 if errors else 0
```

3. Al inicio del cuerpo de `main`, antes de `args = _parser().parse_args(argv)`:
```python
    if argv is None:
        argv = sys.argv[1:]
    if argv and argv[0] == "cortar":
        return _main_cortar(argv[1:])
```

4. En `_parser()`, cambiar la `description` a:
`"Transcribe videos y audios locales con Whisper. Para cortar clips: transcriba cortar --help"`.

`README.md`: agregar después de la sección "Uso como CLI":
````markdown
## Cortar clips
```python
from transcriba import cut, parse_time

clip = cut("entrevista.mp4", start=83.0, end=130.0)                 # exacto → entrevista_01m23s-02m10s.mp4
clip = cut("entrevista.mp4", start=83.0, end=130.0, output="clips/cita.mp4", exact=False)
clip = cut(video, start=seg.start, end=seg.end)                     # directo desde un Segment
parse_time("1:23.5")                                                # → 83.5
```
- `exact=True` (default): re-codifica a H.264/AAC en `.mp4`, preciso al cuadro.
- `exact=False`: copia sin re-codificar; inmediato y sin pérdida, pero puede arrancar en el keyframe anterior.
- Nunca sobrescribe la entrada; un clip existente solo con `force=True`. Si el fin pasa la duración, se recorta con un aviso.

```bash
transcriba cortar entrevista.mp4 01:23-02:10 04:05-04:40
transcriba cortar entrevista.mp4 1:23-2:10 --rapido --out clips/ --force
```
````

`AGENTS.md`: en la primera línea de descripción agregar "y corte de clips por tiempos", y bajo `## Reglas` agregar:
```markdown
- `clips.py` no depende de los backends ni de numpy: cortar no debe requerir un motor de Whisper.
```
y en la línea `Spec:` agregar `· Clips: docs/superpowers/specs/2026-10-06-cortar-clips-design.md`.

- [ ] **Step 4: Correr y verificar**

Run: `uv run pytest -q`
Expected: toda la suite verde, incluidos los tests previos de `tests/test_cli.py` sin cambios.

Run: `uv run transcriba cortar --help`
Expected: uso con `RANGO`, `--rapido`, `--out`, `--force`.

- [ ] **Step 5: Commit**

```bash
git add src/transcriba/cli.py tests/test_cli_cortar.py README.md AGENTS.md
git commit -m "feat: subcomando transcriba cortar; docs de corte de clips"
```
