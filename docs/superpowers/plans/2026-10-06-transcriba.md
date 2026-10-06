# transcriba Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Librería Python + CLI que transcribe videos/audios locales con Whisper, offline, con backend MLX en Apple Silicon y faster-whisper en Linux.

**Architecture:** `transcribe()` orquesta tres piezas independientes: `audio.extract_audio` (ffmpeg → WAV mono 16 kHz temporal), un `Backend` elegido por plataforma (`mlx` / `faster`, imports perezosos) y `Transcript` (dataclass con formateadores txt/srt/vtt/json). La CLI es una capa delgada sobre `transcribe()`.

**Tech Stack:** Python 3.12 (vía uv), hatchling, mlx-whisper 0.4.x, faster-whisper 1.2.x, ffmpeg, pytest.

**Spec:** `docs/superpowers/specs/2026-10-06-transcriba-design.md`

## Global Constraints

- Raíz del proyecto: `/Users/gvaldez/Desktop/Softbot/Proyectos/transcriba` (repo git ya inicializado, rama `main`).
- `requires-python = ">=3.11"`; el entorno de desarrollo fija **3.12** (`.python-version`) porque mlx/ctranslate2 tienen wheels seguros ahí.
- Layout `src/transcriba/`; gestionado con `uv` (`uv run pytest`).
- Paquete base **sin dependencias**; extras: `mlx = ["mlx-whisper>=0.4.3; sys_platform == 'darwin' and platform_machine == 'arm64'"]`, `faster = ["faster-whisper>=1.1"]`, `dev = ["pytest>=8"]`.
- `import transcriba` nunca importa `mlx_whisper` ni `faster_whisper` (imports dentro de los métodos del backend).
- Modelos válidos exactamente: `tiny, base, small, medium, large-v3, large-v3-turbo`. Default `large-v3-turbo`. Idioma default `"es"`; `None` = autodetección (en la CLI: `--language auto`).
- Toda falla esperable lanza `TranscribaError` o subclase, con mensaje en español que diga qué hacer.
- Mensajes de usuario en español. Código (identificadores) en inglés.
- Cada commit termina con:
  ```
  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
  Claude-Session: https://claude.ai/code/session_01U6Gk6KEC2qxgRts1TursoZ
  ```

## Review Focus

1. Nombres de archivo con espacios, acentos y ñ (`Entrevista ñandú 1.mp4`) → se transcriben igual (test en Task 2).
2. Video sin pista de audio → `AudioExtractionError` claro; en lote, la CLI lo reporta y sigue con los demás (tests en Task 2 y Task 5).
3. Audio en silencio / cero segmentos → archivos de salida vacíos pero válidos (`WEBVTT\n`, SRT vacío), sin excepción (test en Task 1).
4. Redondeo de tiempos con acarreo (`59.9996 s` → `00:01:00,000`) y videos de más de una hora (test en Task 1).
5. Dos entradas que producen la misma salida (`video.mp4` y `video.mov` en la misma carpeta) → la segunda se reporta como colisión y **no** sobrescribe la primera (test en Task 5).

---

### Task 1: Scaffold, errores y modelo de datos con formateadores

**Files:**
- Create: `pyproject.toml`, `.python-version`, `.gitignore`, `src/transcriba/__init__.py`, `src/transcriba/errors.py`, `src/transcriba/models.py`
- Test: `tests/test_models.py`

**Interfaces:**
- Produces:
  - `transcriba.errors`: `TranscribaError(Exception)`, y subclases `InputNotFoundError`, `FFmpegNotFoundError`, `AudioExtractionError`, `BackendNotInstalledError`, `UnknownModelError`.
  - `transcriba.models.Segment(start: float, end: float, text: str)` — dataclass frozen.
  - `transcriba.models.Transcript(segments: list[Segment], language: str | None, duration: float)` con propiedad `text -> str` y métodos `to_txt()`, `to_srt()`, `to_vtt()`, `to_json()` → `str`. `__post_init__` hace `strip()` del texto y descarta segmentos vacíos.

- [ ] **Step 1: Instalar uv y crear el scaffold**

```bash
brew install uv
cd /Users/gvaldez/Desktop/Softbot/Proyectos/transcriba
echo "3.12" > .python-version
mkdir -p src/transcriba tests
```

`pyproject.toml`:
```toml
[project]
name = "transcriba"
version = "0.1.0"
description = "Transcripción local de videos y audios con Whisper (MLX en Apple Silicon, faster-whisper en Linux)."
readme = "README.md"
requires-python = ">=3.11"
dependencies = []

[project.optional-dependencies]
mlx = ["mlx-whisper>=0.4.3; sys_platform == 'darwin' and platform_machine == 'arm64'"]
faster = ["faster-whisper>=1.1"]
dev = ["pytest>=8"]

[project.scripts]
transcriba = "transcriba.cli:main"

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/transcriba"]

[tool.pytest.ini_options]
testpaths = ["tests"]
markers = ["slow: carga modelos reales de Whisper (lento, descarga ~75 MB la primera vez)"]
addopts = "-m 'not slow'"
```

`.gitignore`:
```
__pycache__/
*.pyc
.venv/
dist/
.pytest_cache/
```

`README.md` (placeholder mínimo que Task 6 completa; hatchling lo exige):
```markdown
# transcriba

Transcripción local de videos y audios con Whisper.
```

`src/transcriba/__init__.py` (vacío por ahora salvo docstring; Task 4 agrega exports):
```python
"""Transcripción local de videos y audios con Whisper."""
```

`src/transcriba/errors.py`:
```python
class TranscribaError(Exception):
    """Error base de transcriba. Toda falla esperable hereda de aquí."""


class InputNotFoundError(TranscribaError):
    pass


class FFmpegNotFoundError(TranscribaError):
    pass


class AudioExtractionError(TranscribaError):
    pass


class BackendNotInstalledError(TranscribaError):
    pass


class UnknownModelError(TranscribaError):
    pass
```

Run: `uv sync --all-extras`
Expected: crea `.venv` con Python 3.12 e instala mlx-whisper, faster-whisper y pytest sin errores.

- [ ] **Step 2: Escribir los tests de models (fallan)**

`tests/test_models.py`:
```python
import json

from transcriba.models import Segment, Transcript


def make(*segs, language="es", duration=10.0):
    return Transcript(segments=[Segment(*s) for s in segs], language=language, duration=duration)


def test_strips_text_and_drops_empty_segments():
    t = make((0, 1, "  Hola  "), (1, 2, "   "), (2, 3, "mundo"))
    assert [s.text for s in t.segments] == ["Hola", "mundo"]
    assert t.text == "Hola mundo"


def test_to_txt_one_segment_per_line():
    t = make((0, 1, "Hola"), (1, 2, "mundo"))
    assert t.to_txt() == "Hola\nmundo\n"


def test_to_srt():
    t = make((0, 1.5, "Hola"), (1.5, 3.25, "mundo"))
    assert t.to_srt() == (
        "1\n00:00:00,000 --> 00:00:01,500\nHola\n\n"
        "2\n00:00:01,500 --> 00:00:03,250\nmundo\n"
    )


def test_to_vtt():
    t = make((0, 1.5, "Hola"))
    assert t.to_vtt() == "WEBVTT\n\n00:00:00.000 --> 00:00:01.500\nHola\n"


def test_timestamps_over_one_hour_and_rounding_carry():
    t = make((3725.042, 3725.9996, "tarde"))
    assert "01:02:05,042 --> 01:02:06,000" in t.to_srt()
    t2 = make((59.9996, 60.0, "x"))
    assert t2.to_srt().splitlines()[1] == "00:01:00,000 --> 00:01:00,000"


def test_negative_time_clamped_to_zero():
    t = make((-0.01, 1, "x"))
    assert t.to_srt().splitlines()[1].startswith("00:00:00,000")


def test_empty_transcript_outputs_are_valid():
    t = make()
    assert t.text == ""
    assert t.to_txt() == ""
    assert t.to_srt() == ""
    assert t.to_vtt() == "WEBVTT\n"
    assert json.loads(t.to_json())["segments"] == []


def test_to_json_keeps_accents():
    t = make((0, 1, "Canción ñandú"), language="es", duration=1.0)
    raw = t.to_json()
    assert "Canción ñandú" in raw
    data = json.loads(raw)
    assert data == {
        "language": "es",
        "duration": 1.0,
        "text": "Canción ñandú",
        "segments": [{"start": 0, "end": 1, "text": "Canción ñandú"}],
    }
```

- [ ] **Step 3: Correr y verificar que fallan**

Run: `uv run pytest tests/test_models.py -v`
Expected: FAIL / ERROR con `ModuleNotFoundError: No module named 'transcriba.models'`.

- [ ] **Step 4: Implementar `models.py`**

`src/transcriba/models.py`:
```python
from __future__ import annotations

import json
from dataclasses import dataclass


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    text: str


def _timestamp(seconds: float, sep: str) -> str:
    ms = max(0, round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


@dataclass
class Transcript:
    segments: list[Segment]
    language: str | None
    duration: float

    def __post_init__(self) -> None:
        self.segments = [
            Segment(s.start, s.end, s.text.strip()) for s in self.segments if s.text.strip()
        ]

    @property
    def text(self) -> str:
        return " ".join(s.text for s in self.segments)

    def to_txt(self) -> str:
        return "".join(f"{s.text}\n" for s in self.segments)

    def to_srt(self) -> str:
        blocks = [
            f"{i}\n{_timestamp(s.start, ',')} --> {_timestamp(s.end, ',')}\n{s.text}\n"
            for i, s in enumerate(self.segments, 1)
        ]
        return "\n".join(blocks)

    def to_vtt(self) -> str:
        blocks = [
            f"{_timestamp(s.start, '.')} --> {_timestamp(s.end, '.')}\n{s.text}\n"
            for s in self.segments
        ]
        return "WEBVTT\n" + "".join(f"\n{b}" for b in blocks)

    def to_json(self) -> str:
        return json.dumps(
            {
                "language": self.language,
                "duration": self.duration,
                "text": self.text,
                "segments": [
                    {"start": s.start, "end": s.end, "text": s.text} for s in self.segments
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
```

- [ ] **Step 5: Correr y verificar que pasan**

Run: `uv run pytest tests/test_models.py -v`
Expected: 8 passed.

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml .python-version .gitignore README.md uv.lock src tests
git commit -m "feat: scaffold, errores y Transcript con formateadores txt/srt/vtt/json"
```

---

### Task 2: Extracción de audio con ffmpeg

**Files:**
- Create: `src/transcriba/audio.py`
- Test: `tests/test_audio.py`, `tests/conftest.py`

**Interfaces:**
- Consumes: `InputNotFoundError`, `FFmpegNotFoundError`, `AudioExtractionError` de `transcriba.errors`.
- Produces:
  - `transcriba.audio.extract_audio(path: str | Path) -> ContextManager[Path]` — al entrar, el WAV (mono, 16 kHz, PCM s16le) existe; al salir se borra.
  - `transcriba.audio.wav_duration(wav: Path) -> float` — segundos.
  - Fixture pytest `make_media(name: str, *, audio: bool = True, seconds: float = 1.0) -> Path` en `tests/conftest.py` (crea un mp4 con ffmpeg en `tmp_path`), y marcador `requires_ffmpeg`.

- [ ] **Step 1: Escribir conftest y tests (fallan)**

`tests/conftest.py`:
```python
import shutil
import subprocess

import pytest

requires_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg no instalado")


@pytest.fixture
def make_media(tmp_path):
    def _make(name: str, *, audio: bool = True, seconds: float = 1.0):
        out = tmp_path / name
        out.parent.mkdir(parents=True, exist_ok=True)
        cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y",
               "-f", "lavfi", "-i", f"testsrc=size=64x64:rate=10:duration={seconds}"]
        if audio:
            cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=44100:duration={seconds}"]
        # mpeg4 viene en cualquier build de ffmpeg; libx264 no siempre.
        cmd += ["-shortest", "-c:v", "mpeg4"]
        if not audio:
            cmd += ["-an"]
        cmd += [str(out)]
        subprocess.run(cmd, check=True)
        return out

    return _make
```

`tests/test_audio.py`:
```python
import wave

import pytest

from transcriba import audio
from transcriba.errors import AudioExtractionError, FFmpegNotFoundError, InputNotFoundError
from tests.conftest import requires_ffmpeg


@requires_ffmpeg
def test_extracts_mono_16k_wav_and_cleans_up(make_media):
    src = make_media("clip.mp4", seconds=1.0)
    with audio.extract_audio(src) as wav:
        with wave.open(str(wav)) as w:
            assert w.getnchannels() == 1
            assert w.getframerate() == 16000
            assert w.getsampwidth() == 2
        assert audio.wav_duration(wav) == pytest.approx(1.0, abs=0.1)
        kept = wav
    assert not kept.exists()


@requires_ffmpeg
def test_filename_with_spaces_and_accents(make_media):
    src = make_media("Entrevista ñandú 1.mp4")
    with audio.extract_audio(str(src)) as wav:
        assert wav.exists()


def test_missing_file_raises(tmp_path):
    with pytest.raises(InputNotFoundError, match="No existe"):
        with audio.extract_audio(tmp_path / "nope.mp4"):
            pass


def test_missing_ffmpeg_raises(tmp_path, monkeypatch):
    f = tmp_path / "a.mp4"
    f.write_bytes(b"x")
    monkeypatch.setattr(audio.shutil, "which", lambda _: None)
    with pytest.raises(FFmpegNotFoundError, match="ffmpeg"):
        with audio.extract_audio(f):
            pass


@requires_ffmpeg
def test_not_a_media_file_raises(tmp_path):
    f = tmp_path / "falso.mp4"
    f.write_text("no soy un video")
    with pytest.raises(AudioExtractionError, match="falso.mp4"):
        with audio.extract_audio(f):
            pass


@requires_ffmpeg
def test_video_without_audio_track_raises(make_media):
    src = make_media("mudo.mp4", audio=False)
    with pytest.raises(AudioExtractionError, match="mudo.mp4"):
        with audio.extract_audio(src):
            pass
```

Crear también `tests/__init__.py` vacío para que `from tests.conftest import requires_ffmpeg` resuelva.

- [ ] **Step 2: Correr y verificar que fallan**

Run: `uv run pytest tests/test_audio.py -v`
Expected: FAIL con `ImportError: cannot import name 'audio'`.

- [ ] **Step 3: Implementar `audio.py`**

`src/transcriba/audio.py`:
```python
from __future__ import annotations

import shutil
import subprocess
import tempfile
import wave
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from .errors import AudioExtractionError, FFmpegNotFoundError, InputNotFoundError

_WAV_HEADER_BYTES = 44


@contextmanager
def extract_audio(path: str | Path) -> Iterator[Path]:
    """Extrae el audio de `path` a un WAV mono de 16 kHz temporal que se borra al salir."""
    src = Path(path)
    if not src.is_file():
        raise InputNotFoundError(f"No existe el archivo: {src}")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise FFmpegNotFoundError(
            "No se encontró ffmpeg en el PATH. Instálalo: `brew install ffmpeg` (macOS) "
            "o `apt install ffmpeg` (Linux)."
        )
    with tempfile.TemporaryDirectory(prefix="transcriba-") as tmp:
        wav = Path(tmp) / "audio.wav"
        proc = subprocess.run(
            [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
             "-i", str(src), "-vn", "-ac", "1", "-ar", "16000",
             "-c:a", "pcm_s16le", "-f", "wav", str(wav)],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0 or not wav.exists() or wav.stat().st_size <= _WAV_HEADER_BYTES:
            tail = "\n".join(proc.stderr.strip().splitlines()[-5:]) or "el archivo no tiene pista de audio"
            raise AudioExtractionError(f"No se pudo extraer el audio de {src}: {tail}")
        yield wav


def wav_duration(wav: Path) -> float:
    with wave.open(str(wav)) as w:
        return w.getnframes() / w.getframerate()
```

- [ ] **Step 4: Correr y verificar que pasan**

Run: `uv run pytest tests/test_audio.py -v`
Expected: 6 passed.

- [ ] **Step 5: Commit**

```bash
git add src/transcriba/audio.py tests/__init__.py tests/conftest.py tests/test_audio.py
git commit -m "feat: extracción de audio a WAV 16 kHz con ffmpeg"
```

---

### Task 3: Backends (selección, MLX, faster-whisper)

**Files:**
- Create: `src/transcriba/backends/__init__.py`, `src/transcriba/backends/mlx.py`, `src/transcriba/backends/faster.py`
- Test: `tests/test_backends.py`

**Interfaces:**
- Consumes: `Segment` de `transcriba.models`; `BackendNotInstalledError`, `UnknownModelError`, `TranscribaError` de `transcriba.errors`.
- Produces:
  - `transcriba.backends.MODELS: tuple[str, ...] = ("tiny", "base", "small", "medium", "large-v3", "large-v3-turbo")`
  - `transcriba.backends.Backend` (Protocol): atributo `name: str`; método `transcribe(self, wav_path: Path, *, language: str | None, model: str, cache_dir: Path | None) -> tuple[list[Segment], str | None]`.
  - `transcriba.backends.check_model(model: str) -> None` — lanza `UnknownModelError`.
  - `transcriba.backends.get_backend(name: str = "auto") -> Backend` — lanza `BackendNotInstalledError` / `TranscribaError`.
  - `transcriba.backends.mlx.MlxBackend`, `transcriba.backends.faster.FasterBackend`.

- [ ] **Step 1: Escribir tests (fallan)**

`tests/test_backends.py`:
```python
import sys
import types
from pathlib import Path

import pytest

from transcriba import backends
from transcriba.errors import BackendNotInstalledError, TranscribaError, UnknownModelError
from transcriba.models import Segment


def test_check_model_accepts_known_and_rejects_unknown():
    for m in backends.MODELS:
        backends.check_model(m)
    with pytest.raises(UnknownModelError, match="large-v3-turbo"):
        backends.check_model("enorme")


@pytest.mark.parametrize(
    "apple, has_mlx, has_faster, expected",
    [
        (True, True, True, "mlx"),
        (True, False, True, "faster"),
        (False, True, True, "faster"),
        (False, False, True, "faster"),
    ],
)
def test_auto_selection(monkeypatch, apple, has_mlx, has_faster, expected):
    monkeypatch.setattr(backends, "_is_apple_silicon", lambda: apple)
    monkeypatch.setattr(
        backends, "_has", lambda mod: {"mlx_whisper": has_mlx, "faster_whisper": has_faster}[mod]
    )
    assert backends.get_backend("auto").name == expected


def test_auto_with_nothing_installed_names_both_extras(monkeypatch):
    monkeypatch.setattr(backends, "_is_apple_silicon", lambda: True)
    monkeypatch.setattr(backends, "_has", lambda mod: False)
    with pytest.raises(BackendNotInstalledError, match=r"transcriba\[faster\]"):
        backends.get_backend("auto")


def test_explicit_mlx_not_installed(monkeypatch):
    monkeypatch.setattr(backends, "_has", lambda mod: False)
    with pytest.raises(BackendNotInstalledError, match=r"transcriba\[mlx\]"):
        backends.get_backend("mlx")


def test_unknown_backend_name():
    with pytest.raises(TranscribaError, match="auto, mlx o faster"):
        backends.get_backend("gpu")


def test_mlx_backend_maps_result(monkeypatch, tmp_path):
    calls = {}

    def fake_transcribe(audio, path_or_hf_repo, language, verbose):
        calls.update(audio=audio, repo=path_or_hf_repo, language=language)
        return {"language": "es", "segments": [{"start": 0.0, "end": 1.2, "text": " Hola"}]}

    monkeypatch.setitem(sys.modules, "mlx_whisper", types.SimpleNamespace(transcribe=fake_transcribe))
    from transcriba.backends.mlx import MlxBackend

    segs, lang = MlxBackend().transcribe(tmp_path / "a.wav", language="es", model="large-v3-turbo", cache_dir=None)
    assert segs == [Segment(0.0, 1.2, " Hola")]
    assert lang == "es"
    assert calls["repo"] == "mlx-community/whisper-large-v3-turbo"
    assert calls["audio"] == str(tmp_path / "a.wav")


def test_mlx_backend_uses_cache_dir(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setitem(
        sys.modules, "mlx_whisper",
        types.SimpleNamespace(transcribe=lambda audio, path_or_hf_repo, language, verbose:
                              seen.setdefault("repo", path_or_hf_repo) and {"segments": []}),
    )
    monkeypatch.setitem(
        sys.modules, "huggingface_hub",
        types.SimpleNamespace(snapshot_download=lambda repo, cache_dir: f"{cache_dir}/{repo}"),
    )
    from transcriba.backends.mlx import MlxBackend

    segs, lang = MlxBackend().transcribe(tmp_path / "a.wav", language=None, model="tiny", cache_dir=tmp_path)
    assert seen["repo"] == f"{tmp_path}/mlx-community/whisper-tiny-mlx"
    assert segs == []
    assert lang is None


def test_faster_backend_maps_result_and_caches_model(monkeypatch, tmp_path):
    created = []

    class FakeModel:
        def __init__(self, name, device, compute_type, download_root):
            created.append((name, device, compute_type, download_root))

        def transcribe(self, audio, language):
            segs = iter([types.SimpleNamespace(start=0.0, end=2.0, text=" Hola mundo")])
            return segs, types.SimpleNamespace(language="es")

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=FakeModel))
    from transcriba.backends import faster

    monkeypatch.setattr(faster, "_MODEL_CACHE", {})
    be = faster.FasterBackend()
    segs, lang = be.transcribe(tmp_path / "a.wav", language=None, model="tiny", cache_dir=tmp_path)
    be.transcribe(tmp_path / "a.wav", language=None, model="tiny", cache_dir=tmp_path)
    assert segs == [Segment(0.0, 2.0, " Hola mundo")]
    assert lang == "es"
    assert created == [("tiny", "cpu", "int8", str(tmp_path))]


def test_importing_package_does_not_import_engines():
    import subprocess

    code = (
        "import sys, transcriba.backends; "
        "assert 'mlx_whisper' not in sys.modules and 'faster_whisper' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
```

- [ ] **Step 2: Correr y verificar que fallan**

Run: `uv run pytest tests/test_backends.py -v`
Expected: FAIL con `ImportError: cannot import name 'backends'`.

- [ ] **Step 3: Implementar el paquete `backends`**

`src/transcriba/backends/__init__.py`:
```python
from __future__ import annotations

import importlib.util
import platform
import sys
from pathlib import Path
from typing import Protocol

from ..errors import BackendNotInstalledError, TranscribaError, UnknownModelError
from ..models import Segment

MODELS: tuple[str, ...] = ("tiny", "base", "small", "medium", "large-v3", "large-v3-turbo")


class Backend(Protocol):
    name: str

    def transcribe(
        self, wav_path: Path, *, language: str | None, model: str, cache_dir: Path | None
    ) -> tuple[list[Segment], str | None]: ...


def check_model(model: str) -> None:
    if model not in MODELS:
        raise UnknownModelError(f"Modelo desconocido: {model!r}. Opciones: {', '.join(MODELS)}.")


def _is_apple_silicon() -> bool:
    return sys.platform == "darwin" and platform.machine() == "arm64"


def _has(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def get_backend(name: str = "auto") -> Backend:
    if name == "auto":
        if _is_apple_silicon() and _has("mlx_whisper"):
            name = "mlx"
        elif _has("faster_whisper"):
            name = "faster"
        else:
            raise BackendNotInstalledError(
                "No hay ningún motor de Whisper instalado. Instala uno: "
                '`pip install "transcriba[mlx]"` (macOS Apple Silicon) o '
                '`pip install "transcriba[faster]"` (Linux / cualquier CPU).'
            )
    if name == "mlx":
        if not _has("mlx_whisper"):
            raise BackendNotInstalledError(
                'El motor "mlx" no está instalado: `pip install "transcriba[mlx]"` '
                "(solo macOS Apple Silicon)."
            )
        from .mlx import MlxBackend

        return MlxBackend()
    if name == "faster":
        if not _has("faster_whisper"):
            raise BackendNotInstalledError(
                'El motor "faster" no está instalado: `pip install "transcriba[faster]"`.'
            )
        from .faster import FasterBackend

        return FasterBackend()
    raise TranscribaError(f"Motor desconocido: {name!r}. Usa auto, mlx o faster.")
```

`src/transcriba/backends/mlx.py`:
```python
from __future__ import annotations

from pathlib import Path

from ..models import Segment

MLX_REPOS = {
    "tiny": "mlx-community/whisper-tiny-mlx",
    "base": "mlx-community/whisper-base-mlx",
    "small": "mlx-community/whisper-small-mlx",
    "medium": "mlx-community/whisper-medium-mlx",
    "large-v3": "mlx-community/whisper-large-v3-mlx",
    "large-v3-turbo": "mlx-community/whisper-large-v3-turbo",
}


class MlxBackend:
    name = "mlx"

    def transcribe(
        self, wav_path: Path, *, language: str | None, model: str, cache_dir: Path | None
    ) -> tuple[list[Segment], str | None]:
        import mlx_whisper

        repo = MLX_REPOS[model]
        if cache_dir is not None:
            from huggingface_hub import snapshot_download

            repo = snapshot_download(repo, cache_dir=str(cache_dir))
        result = mlx_whisper.transcribe(
            str(wav_path), path_or_hf_repo=repo, language=language, verbose=None
        )
        segments = [
            Segment(float(s["start"]), float(s["end"]), s["text"])
            for s in result.get("segments", [])
        ]
        return segments, result.get("language", language)
```

`src/transcriba/backends/faster.py`:
```python
from __future__ import annotations

from pathlib import Path

from ..models import Segment

# Recargar un modelo cuesta segundos; se reutiliza dentro del proceso.
_MODEL_CACHE: dict[tuple[str, str | None], object] = {}


class FasterBackend:
    name = "faster"

    def _load(self, model: str, cache_dir: Path | None):
        key = (model, str(cache_dir) if cache_dir is not None else None)
        if key not in _MODEL_CACHE:
            from faster_whisper import WhisperModel

            _MODEL_CACHE[key] = WhisperModel(
                model, device="cpu", compute_type="int8", download_root=key[1]
            )
        return _MODEL_CACHE[key]

    def transcribe(
        self, wav_path: Path, *, language: str | None, model: str, cache_dir: Path | None
    ) -> tuple[list[Segment], str | None]:
        segments, info = self._load(model, cache_dir).transcribe(str(wav_path), language=language)
        return [Segment(s.start, s.end, s.text) for s in segments], info.language
```

- [ ] **Step 4: Correr y verificar que pasan**

Run: `uv run pytest tests/test_backends.py -v`
Expected: 11 passed (4 parametrizados + 7).

- [ ] **Step 5: Commit**

```bash
git add src/transcriba/backends tests/test_backends.py
git commit -m "feat: backends mlx y faster-whisper con selección automática"
```

---

### Task 4: `transcribe()` público

**Files:**
- Create: `src/transcriba/core.py`
- Modify: `src/transcriba/__init__.py`
- Test: `tests/test_core.py`

**Interfaces:**
- Consumes: `extract_audio`, `wav_duration` (Task 2); `get_backend`, `check_model` (Task 3); `Transcript`, `Segment` (Task 1).
- Produces:
  - `transcriba.transcribe(path: str | Path, language: str | None = "es", model: str = "large-v3-turbo", backend: str = "auto", cache_dir: str | Path | None = None) -> Transcript`
  - `transcriba.__init__` exporta: `transcribe`, `Transcript`, `Segment`, `TranscribaError`.

- [ ] **Step 1: Escribir tests (fallan)**

`tests/test_core.py`:
```python
from pathlib import Path

import pytest

import transcriba
from transcriba import core
from transcriba.errors import UnknownModelError
from transcriba.models import Segment
from tests.conftest import requires_ffmpeg


class FakeBackend:
    name = "fake"

    def __init__(self):
        self.calls = []

    def transcribe(self, wav_path, *, language, model, cache_dir):
        self.calls.append(dict(wav=wav_path, language=language, model=model, cache_dir=cache_dir))
        assert Path(wav_path).exists()
        return [Segment(0.0, 0.5, " Hola ")], language or "es"


def test_public_exports():
    assert {"transcribe", "Transcript", "Segment", "TranscribaError"} <= set(transcriba.__all__)


@requires_ffmpeg
def test_transcribe_wires_audio_backend_and_duration(make_media, monkeypatch, tmp_path):
    fake = FakeBackend()
    monkeypatch.setattr(core, "get_backend", lambda name: fake)
    src = make_media("clip.mp4", seconds=2.0)

    t = transcriba.transcribe(src, language=None, model="tiny", cache_dir=str(tmp_path))

    assert t.text == "Hola"
    assert t.language == "es"
    assert t.duration == pytest.approx(2.0, abs=0.1)
    assert fake.calls[0]["model"] == "tiny"
    assert fake.calls[0]["language"] is None
    assert fake.calls[0]["cache_dir"] == tmp_path


def test_unknown_model_fails_before_touching_file(tmp_path):
    with pytest.raises(UnknownModelError):
        transcriba.transcribe(tmp_path / "no-existe.mp4", model="enorme")
```

- [ ] **Step 2: Correr y verificar que fallan**

Run: `uv run pytest tests/test_core.py -v`
Expected: FAIL con `ImportError: cannot import name 'core'`.

- [ ] **Step 3: Implementar**

`src/transcriba/core.py`:
```python
from __future__ import annotations

from pathlib import Path

from .audio import extract_audio, wav_duration
from .backends import check_model, get_backend
from .models import Transcript


def transcribe(
    path: str | Path,
    language: str | None = "es",
    model: str = "large-v3-turbo",
    backend: str = "auto",
    cache_dir: str | Path | None = None,
) -> Transcript:
    """Transcribe un video o audio local. `language=None` autodetecta el idioma."""
    check_model(model)
    engine = get_backend(backend)
    with extract_audio(path) as wav:
        duration = wav_duration(wav)
        segments, detected = engine.transcribe(
            wav,
            language=language,
            model=model,
            cache_dir=Path(cache_dir) if cache_dir is not None else None,
        )
    return Transcript(segments=segments, language=detected, duration=duration)
```

`src/transcriba/__init__.py`:
```python
"""Transcripción local de videos y audios con Whisper."""

from .core import transcribe
from .errors import TranscribaError
from .models import Segment, Transcript

__all__ = ["transcribe", "Transcript", "Segment", "TranscribaError"]
```

- [ ] **Step 4: Correr toda la suite**

Run: `uv run pytest -v`
Expected: todos pasan (models 8, audio 6, backends 11, core 3). `test_importing_package_does_not_import_engines` sigue verde ahora que `__init__` importa `core`.

- [ ] **Step 5: Commit**

```bash
git add src/transcriba/core.py src/transcriba/__init__.py tests/test_core.py
git commit -m "feat: transcribe() público que orquesta audio, backend y Transcript"
```

---

### Task 5: CLI `transcriba`

**Files:**
- Create: `src/transcriba/cli.py`
- Test: `tests/test_cli.py`

**Interfaces:**
- Consumes: `transcribe` (Task 4, importado en `cli` como `from .core import transcribe` para poder parchearlo como `cli.transcribe`); `MODELS` (Task 3); `TranscribaError`, `BackendNotInstalledError` (Task 1); `Transcript.to_<fmt>()` (Task 1).
- Produces: `transcriba.cli.main(argv: list[str] | None = None) -> int` (0 ok, 1 si algún archivo falló o no hubo entradas; argparse sale con 2 ante argumentos inválidos). Constantes `MEDIA_EXTS: frozenset[str]`, `FORMATS: tuple[str, ...]`.

- [ ] **Step 1: Escribir tests (fallan)**

`tests/test_cli.py`:
```python
import pytest

from transcriba import cli
from transcriba.errors import AudioExtractionError, BackendNotInstalledError
from transcriba.models import Segment, Transcript


@pytest.fixture
def fake(monkeypatch):
    calls = []

    def _transcribe(path, language, model, backend):
        calls.append(dict(path=path, language=language, model=model, backend=backend))
        if "roto" in path.name:
            raise AudioExtractionError(f"No se pudo extraer el audio de {path}")
        return Transcript([Segment(0, 1, f"texto de {path.stem}")], "es", 1.0)

    monkeypatch.setattr(cli, "transcribe", _transcribe)
    return calls


def touch(p):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x")
    return p


def test_single_file_default_formats(tmp_path, fake):
    v = touch(tmp_path / "clip.mp4")
    assert cli.main([str(v)]) == 0
    assert (tmp_path / "clip.txt").read_text(encoding="utf-8") == "texto de clip\n"
    assert (tmp_path / "clip.srt").exists()
    assert not (tmp_path / "clip.vtt").exists()
    assert fake[0]["language"] == "es"
    assert fake[0]["model"] == "large-v3-turbo"
    assert fake[0]["backend"] == "auto"


def test_folder_is_recursive_and_ignores_non_media(tmp_path, fake):
    touch(tmp_path / "a.mp4")
    touch(tmp_path / "sub" / "b.MOV")
    touch(tmp_path / "notas.pdf")
    assert cli.main([str(tmp_path), "--format", "vtt"]) == 0
    assert (tmp_path / "a.vtt").exists()
    assert (tmp_path / "sub" / "b.vtt").exists()
    assert len(fake) == 2


def test_skips_already_transcribed_unless_force(tmp_path, fake):
    v = touch(tmp_path / "clip.mp4")
    cli.main([str(v)])
    cli.main([str(v)])
    assert len(fake) == 1
    cli.main([str(v), "--force"])
    assert len(fake) == 2


def test_partial_failure_continues_and_exits_1(tmp_path, fake):
    touch(tmp_path / "1-roto.mp4")
    touch(tmp_path / "2-bien.mp4")
    assert cli.main([str(tmp_path)]) == 1
    assert (tmp_path / "2-bien.txt").exists()
    assert not (tmp_path / "1-roto.txt").exists()


def test_out_dir_mirrors_folder_structure(tmp_path, fake):
    src = tmp_path / "src"
    touch(src / "x" / "clip.mp4")
    out = tmp_path / "out"
    assert cli.main([str(src), "--out", str(out), "--format", "json"]) == 0
    assert (out / "x" / "clip.json").exists()


def test_output_collision_is_reported_not_overwritten(tmp_path, fake):
    touch(tmp_path / "video.mov")
    touch(tmp_path / "video.mp4")
    assert cli.main([str(tmp_path)]) == 1
    assert len(fake) == 1
    assert (tmp_path / "video.txt").read_text(encoding="utf-8") == "texto de video\n"


def test_missing_input_exits_1(tmp_path, fake, capsys):
    assert cli.main([str(tmp_path / "nada.mp4")]) == 1
    assert "nada.mp4" in capsys.readouterr().err


def test_language_auto_means_none(tmp_path, fake):
    v = touch(tmp_path / "clip.mp4")
    cli.main([str(v), "--language", "auto"])
    assert fake[0]["language"] is None


def test_invalid_format_is_usage_error(tmp_path, fake):
    v = touch(tmp_path / "clip.mp4")
    with pytest.raises(SystemExit) as e:
        cli.main([str(v), "--format", "docx"])
    assert e.value.code == 2


def test_backend_not_installed_aborts_batch(tmp_path, monkeypatch, capsys):
    calls = []

    def _boom(path, language, model, backend):
        calls.append(path)
        raise BackendNotInstalledError('pip install "transcriba[mlx]"')

    monkeypatch.setattr(cli, "transcribe", _boom)
    touch(tmp_path / "a.mp4")
    touch(tmp_path / "b.mp4")
    assert cli.main([str(tmp_path), "--backend", "mlx"]) == 1
    assert len(calls) == 1
    assert "transcriba[mlx]" in capsys.readouterr().err


def test_empty_folder_exits_1(tmp_path, fake, capsys):
    assert cli.main([str(tmp_path)]) == 1
    assert "No se encontraron" in capsys.readouterr().err
```

- [ ] **Step 2: Correr y verificar que fallan**

Run: `uv run pytest tests/test_cli.py -v`
Expected: FAIL con `ImportError: cannot import name 'cli'`.

- [ ] **Step 3: Implementar `cli.py`**

`src/transcriba/cli.py`:
```python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .backends import MODELS
from .core import transcribe
from .errors import BackendNotInstalledError, TranscribaError

MEDIA_EXTS = frozenset({
    ".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".flv", ".wmv", ".mpg", ".mpeg",
    ".3gp", ".ts", ".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".wma",
})
FORMATS: tuple[str, ...] = ("txt", "srt", "vtt", "json")


def _formats(value: str) -> list[str]:
    fmts = [f.strip().lower() for f in value.split(",") if f.strip()]
    bad = [f for f in fmts if f not in FORMATS]
    if bad or not fmts:
        raise argparse.ArgumentTypeError(
            f"formato inválido: {', '.join(bad) or value!r}. Opciones: {', '.join(FORMATS)}."
        )
    return fmts


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="transcriba", description="Transcribe videos y audios locales con Whisper."
    )
    p.add_argument("inputs", nargs="+", type=Path, help="archivos o carpetas (recursivo)")
    p.add_argument("--format", type=_formats, default=["txt", "srt"],
                   help="formatos separados por coma: txt,srt,vtt,json (default: txt,srt)")
    p.add_argument("--out", type=Path, help="carpeta de salida (default: junto a cada video)")
    p.add_argument("--model", choices=MODELS, default="large-v3-turbo")
    p.add_argument("--language", default="es", help="código de idioma o 'auto' (default: es)")
    p.add_argument("--backend", choices=("auto", "mlx", "faster"), default="auto")
    p.add_argument("--force", action="store_true", help="re-transcribir aunque ya exista la salida")
    return p


def _collect(inputs: list[Path]) -> tuple[list[tuple[Path, Path]], list[Path]]:
    """Devuelve ([(archivo, ruta relativa para --out)], [entradas inexistentes])."""
    found: list[tuple[Path, Path]] = []
    missing: list[Path] = []
    for item in inputs:
        if item.is_dir():
            for f in sorted(item.rglob("*")):
                if f.is_file() and f.suffix.lower() in MEDIA_EXTS:
                    found.append((f, f.relative_to(item)))
        elif item.is_file():
            found.append((item, Path(item.name)))
        else:
            missing.append(item)
    return found, missing


def _err(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    language = None if args.language.lower() == "auto" else args.language
    items, missing = _collect(args.inputs)

    errors = 0
    for m in missing:
        _err(f"✗ {m}: no existe")
        errors += 1
    if not items:
        if not missing:
            _err("No se encontraron videos ni audios en las rutas indicadas.")
        return 1

    planned: set[Path] = set()
    total = len(items)
    for i, (src, rel) in enumerate(items, 1):
        base = (args.out / rel) if args.out else src
        outputs = {fmt: base.with_suffix(f".{fmt}") for fmt in args.format}
        if planned & set(outputs.values()):
            _err(f"[{i}/{total}] ✗ {src}: su salida choca con otro archivo del lote; se omite")
            errors += 1
            continue
        planned.update(outputs.values())

        if not args.force and all(p.exists() for p in outputs.values()):
            print(f"[{i}/{total}] ⏭  {src} (ya transcrito)", flush=True)
            continue

        print(f"[{i}/{total}] {src} …", flush=True)
        try:
            t = transcribe(src, language=language, model=args.model, backend=args.backend)
        except BackendNotInstalledError as e:
            _err(f"✗ {e}")
            return 1
        except TranscribaError as e:
            _err(f"   ✗ {e}")
            errors += 1
            continue

        for fmt, path in outputs.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(getattr(t, f"to_{fmt}")(), encoding="utf-8")
        print(f"   ✓ {t.duration:.0f} s de audio, {len(t.segments)} segmentos", flush=True)

    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
```

Nota: el orden de `rglob` + `sorted` garantiza que en `test_output_collision_is_reported_not_overwritten` se procese `video.mov` antes que `video.mp4`; el test sólo verifica que haya una transcripción y que no se sobrescriba, no cuál gana.

- [ ] **Step 4: Correr y verificar que pasan**

Run: `uv run pytest tests/test_cli.py -v`
Expected: 11 passed.

- [ ] **Step 5: Probar el entry point a mano**

Run: `uv run transcriba --help`
Expected: muestra uso con `--format`, `--out`, `--model`, `--language`, `--backend`, `--force`.

- [ ] **Step 6: Commit**

```bash
git add src/transcriba/cli.py tests/test_cli.py
git commit -m "feat: CLI transcriba para archivos y carpetas por lotes"
```

---

### Task 6: Integración real con Whisper, README y AGENTS.md

**Files:**
- Create: `tests/fixtures/hola.wav`, `tests/test_integration.py`, `AGENTS.md`, `CLAUDE.md` (symlink a `AGENTS.md`)
- Modify: `README.md`

**Interfaces:**
- Consumes: `transcriba.transcribe`, `transcriba.backends._has` (Task 3/4).

- [ ] **Step 1: Generar el fixture de voz**

```bash
say -v '?' | grep -E 'es_(MX|ES)'          # confirma que Paulina (es_MX) existe; si no, usa la primera voz es_MX/es_ES listada
say -v Paulina -o /tmp/hola.aiff "Hola, esta es una prueba de transcripción."
mkdir -p tests/fixtures
ffmpeg -nostdin -loglevel error -y -i /tmp/hola.aiff -ac 1 -ar 16000 -c:a pcm_s16le tests/fixtures/hola.wav
ls -lh tests/fixtures/hola.wav             # ~100 KB
```

- [ ] **Step 2: Escribir el test de integración**

`tests/test_integration.py`:
```python
from pathlib import Path

import pytest

from transcriba import backends, transcribe
from tests.conftest import requires_ffmpeg

FIXTURE = Path(__file__).parent / "fixtures" / "hola.wav"

ENGINES = [
    pytest.param("mlx", marks=pytest.mark.skipif(
        not (backends._is_apple_silicon() and backends._has("mlx_whisper")), reason="mlx no disponible")),
    pytest.param("faster", marks=pytest.mark.skipif(
        not backends._has("faster_whisper"), reason="faster-whisper no instalado")),
]


@pytest.mark.slow
@requires_ffmpeg
@pytest.mark.parametrize("engine", ENGINES)
def test_real_transcription_with_tiny(engine):
    t = transcribe(FIXTURE, language="es", model="tiny", backend=engine)
    assert t.segments, "no salió ningún segmento"
    assert [s.start for s in t.segments] == sorted(s.start for s in t.segments)
    assert t.duration > 1.0
    words = t.text.lower()
    assert "hola" in words or "prueba" in words, words
```

- [ ] **Step 3: Correr la integración**

Run: `uv run pytest -m slow -v`
Expected: 2 passed en esta Mac (mlx y faster). La primera vez descarga ~75 MB por motor.

Run: `uv run pytest -v`
Expected: la suite rápida pasa completa y `test_integration` aparece deseleccionado.

- [ ] **Step 4: Probar end-to-end con la CLI**

```bash
uv run transcriba tests/fixtures/hola.wav --model tiny --out /tmp/transcriba-e2e --format txt,srt
cat /tmp/transcriba-e2e/hola.txt /tmp/transcriba-e2e/hola.srt
```
Expected: texto en español con "Hola" y un SRT válido; exit 0.

- [ ] **Step 5: README y AGENTS.md**

`README.md`:
````markdown
# transcriba

Transcripción **local y offline** de videos y audios con Whisper.
Usa MLX en Macs con Apple Silicon y faster-whisper (CPU) en Linux, con la misma interfaz.

## Requisitos
- Python ≥ 3.11
- `ffmpeg` en el PATH (`brew install ffmpeg` / `apt install ffmpeg`)

## Instalación en otro proyecto
```bash
# Mac Apple Silicon
pip install "transcriba[mlx] @ git+ssh://git@github.com/SoftbotMX/transcriba.git"
# Linux / VPS
pip install "transcriba[faster] @ git+ssh://git@github.com/SoftbotMX/transcriba.git"
```

## Uso como librería
```python
from transcriba import transcribe, TranscribaError

t = transcribe("entrevista.mp4")                 # español, large-v3-turbo, motor automático
t = transcribe("clip.mov", language=None)        # autodetecta idioma
t = transcribe("x.mp4", model="small", cache_dir="/data/modelos")

print(t.text, t.language, t.duration)
for s in t.segments:
    print(s.start, s.end, s.text)
open("x.srt", "w").write(t.to_srt())             # también to_txt / to_vtt / to_json
```
Toda falla esperable lanza `TranscribaError` con un mensaje que explica qué hacer.

## Uso como CLI
```bash
transcriba video.mp4                         # deja video.txt y video.srt al lado
transcriba carpeta/ --format srt,vtt,json    # recursivo; salta los ya transcritos
transcriba carpeta/ --out salidas/ --force   # re-transcribe en otra carpeta
transcriba x.mp4 --language auto --model large-v3 --backend faster
```

## Modelos y caché
| Modelo | Disco aprox. |
|---|---|
| tiny | 75 MB |
| base | 145 MB |
| small | 480 MB |
| medium | 1.5 GB |
| **large-v3-turbo** (default) | 1.6 GB |
| large-v3 | 3.1 GB |

Se descargan una vez al caché de Hugging Face (`~/.cache/huggingface/hub`, o `HF_HOME`),
o a `cache_dir`. Cada motor descarga su propio formato.

## Desarrollo
```bash
uv sync --all-extras
uv run pytest            # suite rápida, sin modelos
uv run pytest -m slow    # integración real con el modelo tiny
```
````

`AGENTS.md`:
```markdown
# transcriba

Librería + CLI de transcripción local con Whisper (MLX en Apple Silicon, faster-whisper en Linux).
Spec: `docs/superpowers/specs/2026-10-06-transcriba-design.md`. Plan: `docs/superpowers/plans/2026-10-06-transcriba.md`.

## Carga de contexto
Al iniciar sesión, lee solo este archivo y el spec. No cargues el índice global de memoria.

## Comandos
- `uv sync --all-extras` — entorno (Python 3.12, fijado en `.python-version`)
- `uv run pytest` — suite rápida (sin modelos)
- `uv run pytest -m slow` — integración real con `tiny`
- `uv run transcriba --help`

## Reglas
- `import transcriba` no debe importar `mlx_whisper` ni `faster_whisper` (hay un test que lo vigila).
- Toda falla esperable lanza `TranscribaError` o subclase, con mensaje en español accionable.
- Lógica nueva entra por TDD; los tests rápidos usan backends falsos, nunca modelos reales.
- Fuera de alcance salvo decisión explícita: diarización, traducción, app web, servicio HTTP.
```

```bash
ln -s AGENTS.md CLAUDE.md
```

- [ ] **Step 6: Commit**

```bash
git add tests/fixtures/hola.wav tests/test_integration.py README.md AGENTS.md CLAUDE.md
git commit -m "test: integración real con tiny; docs: README y AGENTS.md"
```
