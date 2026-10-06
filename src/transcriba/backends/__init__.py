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
