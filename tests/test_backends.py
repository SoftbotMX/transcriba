import os
import sys
import types
from pathlib import Path

import pytest

from transcriba import backends
from transcriba.errors import BackendNotInstalledError, TranscribaError, UnknownModelError
from transcriba.models import Segment


def _silent_wav(path, frames=160):
    import wave

    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * frames)
    return path


def test_check_model_accepts_known_and_rejects_unknown():
    for m in backends.MODELS:
        backends.check_model(m)
    with pytest.raises(UnknownModelError, match="large-v3-turbo"):
        backends.check_model("enorme")


@pytest.mark.parametrize(
    "apple, has_mlx, has_faster, expected",
    [
        (True, True, True, "mlx"),
        (True, False, True, "faster"),
        (False, True, True, "faster"),
        (False, False, True, "faster"),
    ],
)
def test_auto_selection(monkeypatch, apple, has_mlx, has_faster, expected):
    monkeypatch.setattr(backends, "_is_apple_silicon", lambda: apple)
    monkeypatch.setattr(
        backends, "_has", lambda mod: {"mlx_whisper": has_mlx, "faster_whisper": has_faster}[mod]
    )
    assert backends.get_backend("auto").name == expected


def test_auto_with_nothing_installed_names_both_extras(monkeypatch):
    monkeypatch.setattr(backends, "_is_apple_silicon", lambda: True)
    monkeypatch.setattr(backends, "_has", lambda mod: False)
    with pytest.raises(BackendNotInstalledError, match=r"transcriba\[faster\]"):
        backends.get_backend("auto")


def test_explicit_mlx_not_installed(monkeypatch):
    monkeypatch.setattr(backends, "_has", lambda mod: False)
    with pytest.raises(BackendNotInstalledError, match=r"transcriba\[mlx\]"):
        backends.get_backend("mlx")


def test_unknown_backend_name():
    with pytest.raises(TranscribaError, match="auto, mlx o faster"):
        backends.get_backend("gpu")


def test_mlx_backend_maps_result(monkeypatch, tmp_path):
    calls = {}

    def fake_transcribe(audio, path_or_hf_repo, language, verbose):
        calls.update(audio=audio, repo=path_or_hf_repo, language=language)
        return {"language": "es", "segments": [{"start": 0.0, "end": 1.2, "text": " Hola"}]}

    monkeypatch.setitem(sys.modules, "mlx_whisper", types.SimpleNamespace(transcribe=fake_transcribe))
    from transcriba.backends.mlx import MlxBackend

    wav = _silent_wav(tmp_path / "a.wav", frames=160)
    segs, lang = MlxBackend().transcribe(wav, language="es", model="large-v3-turbo", cache_dir=None)
    assert segs == [Segment(0.0, 1.2, " Hola")]
    assert lang == "es"
    assert calls["repo"] == "mlx-community/whisper-large-v3-turbo"
    # audio ya decodificado: mlx_whisper no vuelve a correr ffmpeg sobre el WAV
    import numpy as np

    assert isinstance(calls["audio"], np.ndarray)
    assert calls["audio"].dtype == np.float32
    assert len(calls["audio"]) == 160


def test_mlx_backend_uses_cache_dir(monkeypatch, tmp_path):
    seen = {}

    def fake_transcribe(audio, path_or_hf_repo, language, verbose):
        seen["repo"] = path_or_hf_repo
        return {"segments": []}

    monkeypatch.setitem(sys.modules, "mlx_whisper", types.SimpleNamespace(transcribe=fake_transcribe))
    monkeypatch.setitem(
        sys.modules, "huggingface_hub",
        types.SimpleNamespace(snapshot_download=lambda repo, cache_dir: f"{cache_dir}/{repo}"),
    )
    from transcriba.backends import mlx

    monkeypatch.setattr(mlx, "_RESOLVED", {})
    wav = _silent_wav(tmp_path / "a.wav")
    segs, lang = mlx.MlxBackend().transcribe(wav, language=None, model="tiny", cache_dir=tmp_path)
    assert seen["repo"] == f"{tmp_path}/mlx-community/whisper-tiny-mlx"
    assert segs == []
    assert lang is None


def test_faster_backend_maps_result_and_caches_model(monkeypatch, tmp_path):
    created = []

    class FakeModel:
        def __init__(self, name, device, compute_type, download_root):
            created.append((name, device, compute_type, download_root))

        def transcribe(self, audio, language):
            segs = iter([types.SimpleNamespace(start=0.0, end=2.0, text=" Hola mundo")])
            return segs, types.SimpleNamespace(language="es")

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=FakeModel))
    from transcriba.backends import faster

    monkeypatch.setattr(faster, "_MODEL_CACHE", {})
    wav = _silent_wav(tmp_path / "a.wav")
    be = faster.FasterBackend()
    segs, lang = be.transcribe(wav, language=None, model="tiny", cache_dir=tmp_path)
    be.transcribe(wav, language=None, model="tiny", cache_dir=tmp_path)
    assert segs == [Segment(0.0, 2.0, " Hola mundo")]
    assert lang == "es"
    assert created == [("tiny", "cpu", "int8", str(tmp_path))]


def test_importing_package_does_not_import_engines():
    import subprocess

    code = (
        "import sys, transcriba.backends; "
        "assert 'mlx_whisper' not in sys.modules and 'faster_whisper' not in sys.modules"
    )
    # PYTHONPATH explícito: en macOS los .pth del venv pueden quedar ocultos e ignorados.
    src = str(Path(__file__).resolve().parents[1] / "src")
    subprocess.run([sys.executable, "-c", code], check=True, env={**os.environ, "PYTHONPATH": src})


def test_faster_backend_passes_decoded_audio_not_path(monkeypatch, tmp_path):
    """faster-whisper decodifica rutas con PyAV, y PyAV 19 rompió su llamada
    (`metadata_errors`). Le pasamos el WAV ya decodificado como float32 en [-1, 1]."""
    import wave

    import numpy as np

    wav = tmp_path / "a.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(np.array([0, 16384, -32768], dtype="<i2").tobytes())

    received = {}

    class FakeModel:
        def __init__(self, *args, **kwargs):
            pass

        def transcribe(self, audio, language):
            received["audio"] = audio
            return iter([]), types.SimpleNamespace(language="es")

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=FakeModel))
    from transcriba.backends import faster

    monkeypatch.setattr(faster, "_MODEL_CACHE", {})
    faster.FasterBackend().transcribe(wav, language="es", model="tiny", cache_dir=None)
    audio = received["audio"]
    assert isinstance(audio, np.ndarray)
    assert audio.dtype == np.float32
    assert audio.tolist() == [0.0, 0.5, -1.0]


def test_mlx_cache_dir_resolves_snapshot_once_per_process(monkeypatch, tmp_path):
    """Con cache_dir, snapshot_download consulta el Hub; no debe repetirse en cada video."""
    downloads = []
    monkeypatch.setitem(
        sys.modules, "mlx_whisper",
        types.SimpleNamespace(transcribe=lambda audio, path_or_hf_repo, language, verbose: {"segments": []}),
    )
    monkeypatch.setitem(
        sys.modules, "huggingface_hub",
        types.SimpleNamespace(snapshot_download=lambda repo, cache_dir: downloads.append(repo) or f"{cache_dir}/{repo}"),
    )
    from transcriba.backends import mlx

    monkeypatch.setattr(mlx, "_RESOLVED", {})
    wav = _silent_wav(tmp_path / "a.wav")
    be = mlx.MlxBackend()
    be.transcribe(wav, language="es", model="tiny", cache_dir=tmp_path)
    be.transcribe(wav, language="es", model="tiny", cache_dir=tmp_path)
    assert downloads == ["mlx-community/whisper-tiny-mlx"]
