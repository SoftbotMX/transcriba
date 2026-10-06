import shutil
import subprocess

import pytest

requires_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg no instalado")


@pytest.fixture
def make_media(tmp_path):
    def _make(name: str, *, audio: bool = True, seconds: float = 1.0):
        out = tmp_path / name
        out.parent.mkdir(parents=True, exist_ok=True)
        cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y",
               "-f", "lavfi", "-i", f"testsrc=size=64x64:rate=10:duration={seconds}"]
        if audio:
            cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=44100:duration={seconds}"]
        # mpeg4 viene en cualquier build de ffmpeg; libx264 no siempre.
        cmd += ["-shortest", "-c:v", "mpeg4"]
        if not audio:
            cmd += ["-an"]
        cmd += [str(out)]
        subprocess.run(cmd, check=True)
        return out

    return _make
