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


@requires_ffmpeg
def test_unexpected_engine_error_becomes_transcriba_error(make_media, monkeypatch):
    class Boom:
        name = "boom"

        def transcribe(self, wav_path, *, language, model, cache_dir):
            raise ValueError("language xx not supported")

    monkeypatch.setattr(core, "get_backend", lambda name: Boom())
    src = make_media("clip.mp4")
    with pytest.raises(transcriba.TranscribaError, match="clip.mp4.*language xx not supported"):
        transcriba.transcribe(src)
