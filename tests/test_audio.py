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


@requires_ffmpeg
def test_zero_length_audio_raises(tmp_path):
    import subprocess

    src = tmp_path / "vacio.wav"
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi",
                    "-i", "anullsrc=r=16000:cl=mono", "-t", "0", str(src)], check=True)
    with pytest.raises(AudioExtractionError, match="vacio.wav"):
        with audio.extract_audio(src):
            pass


def test_read_wav_returns_float32_in_unit_range(tmp_path):
    import numpy as np

    wav = tmp_path / "a.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(np.array([0, 16384, -32768], dtype="<i2").tobytes())
    data = audio.read_wav(wav)
    assert data.dtype == np.float32
    assert data.tolist() == [0.0, 0.5, -1.0]


def test_unusable_temp_dir_becomes_audio_extraction_error(tmp_path, monkeypatch):
    f = tmp_path / "a.mp4"
    f.write_bytes(b"x")
    monkeypatch.setattr(audio.shutil, "which", lambda _: "/usr/bin/ffmpeg")

    def no_tmp(*args, **kwargs):
        raise FileNotFoundError("No usable temporary directory found")

    monkeypatch.setattr(audio.tempfile, "TemporaryDirectory", no_tmp)
    with pytest.raises(AudioExtractionError, match="temporal"):
        with audio.extract_audio(f):
            pass


def test_ffmpeg_launch_failure_becomes_audio_extraction_error(tmp_path, monkeypatch):
    f = tmp_path / "a.mp4"
    f.write_bytes(b"x")
    monkeypatch.setattr(audio.shutil, "which", lambda _: "/no/existe/ffmpeg")

    def boom(*args, **kwargs):
        raise PermissionError("Permission denied")

    monkeypatch.setattr(audio.subprocess, "run", boom)
    with pytest.raises(AudioExtractionError, match="ffmpeg"):
        with audio.extract_audio(f):
            pass


@requires_ffmpeg
@pytest.mark.parametrize("name", ["-video.mp4", "entrevista:p2.mp4"])
def test_relative_names_that_look_like_options_or_protocols(make_media, monkeypatch, name):
    src = make_media(name)
    monkeypatch.chdir(src.parent)
    with audio.extract_audio(name) as wav:
        assert wav.exists()
