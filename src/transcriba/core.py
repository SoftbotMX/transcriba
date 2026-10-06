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
