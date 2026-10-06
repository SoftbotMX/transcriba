from __future__ import annotations

import shutil
import subprocess
import tempfile
import wave
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from .errors import AudioExtractionError, FFmpegNotFoundError, InputNotFoundError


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
        # Se cuentan muestras, no bytes: ffmpeg agrega chunks al header y un WAV vacío pesa ~78 B.
        if proc.returncode != 0 or not wav.exists() or _frames(wav) == 0:
            tail = "\n".join(proc.stderr.strip().splitlines()[-5:]) or "el archivo no tiene pista de audio"
            raise AudioExtractionError(f"No se pudo extraer el audio de {src}: {tail}")
        yield wav


def _frames(wav: Path) -> int:
    try:
        with wave.open(str(wav)) as w:
            return w.getnframes()
    except (wave.Error, EOFError):
        return 0


def wav_duration(wav: Path) -> float:
    with wave.open(str(wav)) as w:
        return w.getnframes() / w.getframerate()


def read_wav(wav: Path):
    """WAV PCM s16le mono (el que produce `extract_audio`) → numpy float32 en [-1, 1].

    numpy llega con cualquiera de los motores; se importa aquí para que el paquete base no lo exija.
    """
    import numpy as np

    with wave.open(str(wav)) as w:
        audio = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32)
    audio /= 32768.0  # in-place: en videos largos evita una tercera copia en memoria
    return audio
