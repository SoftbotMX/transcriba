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
