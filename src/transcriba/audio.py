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
    try:
        tmpdir = tempfile.TemporaryDirectory(prefix="transcriba-")
    except OSError as e:
        raise AudioExtractionError(
            f"No se pudo crear un directorio temporal para {src}: {e}. "
            "Revisa TMPDIR y el espacio libre en disco."
        ) from e
    with tmpdir as tmp:
        wav = Path(tmp) / "audio.wav"
        try:
            proc = subprocess.run(
                [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                 "-i", str(src.resolve()), "-vn", "-ac", "1", "-ar", "16000",
                 "-c:a", "pcm_s16le", "-f", "wav", str(wav)],
                capture_output=True,
                text=True,
            )
        except OSError as e:
            raise AudioExtractionError(f"No se pudo ejecutar ffmpeg ({ffmpeg}) para {src}: {e}") from e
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

    # Por bloques sobre un arreglo prealocado: el pico es el float32 final más un bloque,
    # no los bytes PCM completos más su conversión (~1/3 menos con audio de horas).
    block = 16000 * 60
    with wave.open(str(wav)) as w:
        audio = np.empty(w.getnframes(), dtype=np.float32)
        pos = 0
        while chunk := w.readframes(block):
            samples = np.frombuffer(chunk, dtype="<i2")
            audio[pos:pos + len(samples)] = samples
            pos += len(samples)
    audio = audio[:pos]
    audio /= 32768.0
    return audio
