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
