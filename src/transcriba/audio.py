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
