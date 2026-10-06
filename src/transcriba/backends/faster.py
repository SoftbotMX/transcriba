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
