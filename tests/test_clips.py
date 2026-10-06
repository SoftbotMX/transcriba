import pytest

from transcriba import clips
from transcriba.errors import InvalidTimeError, TranscribaError


@pytest.mark.parametrize(
    "text, expected",
    [
        ("83", 83.0),
        ("0", 0.0),
        ("1:23", 83.0),
        ("1:23.5", 83.5),
        ("01:23,250", 83.25),
        ("1:02:03", 3723.0),
        ("01:02:03,250", 3723.25),
        (" 5 ", 5.0),
        ("90:00", 5400.0),
    ],
)
def test_parse_time_valid(text, expected):
    assert clips.parse_time(text) == pytest.approx(expected)


@pytest.mark.parametrize("text", ["", "abc", "-5", "1:2:3:4", "1:75", "1:60:00", "1.2.3", "1:", ":30"])
def test_parse_time_invalid(text):
    with pytest.raises(InvalidTimeError, match="Tiempo inválido"):
        clips.parse_time(text)


def test_new_errors_are_transcriba_errors():
    from transcriba import errors

    for name in ("InvalidTimeError", "InvalidRangeError", "ClipExistsError", "ClipError"):
        assert issubclass(getattr(errors, name), TranscribaError)


@pytest.mark.parametrize(
    "seconds, label",
    [(0, "00m00s"), (83, "01m23s"), (83.5, "01m23.5s"), (83.25, "01m23.25s"), (3723, "1h02m03s"), (59.9996, "01m00s")],
)
def test_label(seconds, label):
    assert clips._label(seconds) == label


import subprocess
from pathlib import Path

from transcriba.errors import ClipError, ClipExistsError, InputNotFoundError, InvalidRangeError
from tests.conftest import requires_ffmpeg


def probe(path, entry="format=duration"):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", entry, "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout.split()
    return out


def duration(path):
    return float(probe(path)[0])


def leftovers(folder):
    return [p.name for p in Path(folder).iterdir() if p.name.startswith(".")]


@requires_ffmpeg
def test_exact_cut_has_requested_duration_and_default_name(make_media):
    src = make_media("v.mp4", seconds=4.0)
    clip = clips.cut(src, start=1.0, end=2.5)
    assert clip == src.with_name("v_00m01s-00m02.5s.mp4")
    assert duration(clip) == pytest.approx(1.5, abs=0.1)
    assert "h264" in probe(clip, "stream=codec_name")


@requires_ffmpeg
def test_fast_cut_keeps_container_and_is_close(make_media):
    src = make_media("v.mkv", seconds=4.0)
    clip = clips.cut(src, start=1.0, end=2.5, exact=False)
    assert clip.suffix == ".mkv"
    assert 0 < duration(clip) <= 1.5 + 2.0


@requires_ffmpeg
def test_explicit_output_creates_folders(make_media, tmp_path):
    src = make_media("v.mp4", seconds=4.0)
    dest = tmp_path / "nota-123" / "clips" / "cita.mp4"
    assert clips.cut(src, 0.5, 1.5, output=dest) == dest
    assert dest.is_file()


@requires_ffmpeg
def test_name_with_spaces_and_accents(make_media):
    src = make_media("Entrevista ñandú.mp4", seconds=4.0)
    clip = clips.cut(src, 1, 2)
    assert clip.name == "Entrevista ñandú_00m01s-00m02s.mp4"
    assert clip.is_file()


@pytest.mark.parametrize("start, end", [(-1, 2), (2, 2), (3, 1)])
def test_invalid_range(tmp_path, start, end):
    f = tmp_path / "v.mp4"
    f.write_bytes(b"x")
    with pytest.raises(InvalidRangeError):
        clips.cut(f, start, end)


def test_missing_input(tmp_path):
    with pytest.raises(InputNotFoundError):
        clips.cut(tmp_path / "nada.mp4", 0, 1)


@requires_ffmpeg
def test_start_beyond_video_is_error(make_media):
    src = make_media("v.mp4", seconds=4.0)
    with pytest.raises(InvalidRangeError, match="fuera del video"):
        clips.cut(src, 10, 12)


@requires_ffmpeg
def test_end_beyond_video_is_clipped_with_warning(make_media):
    src = make_media("v.mp4", seconds=4.0)
    with pytest.warns(UserWarning, match="se recorta"):
        clip = clips.cut(src, 3, 10)
    assert duration(clip) == pytest.approx(1.0, abs=0.15)


@requires_ffmpeg
def test_existing_clip_needs_force(make_media):
    src = make_media("v.mp4", seconds=4.0)
    clip = clips.cut(src, 1, 2)
    with pytest.raises(ClipExistsError, match="force"):
        clips.cut(src, 1, 2)
    clip.write_bytes(b"viejo")
    assert clips.cut(src, 1, 2, force=True) == clip
    assert clip.stat().st_size > 100


@requires_ffmpeg
@pytest.mark.parametrize("force", [False, True])
def test_never_overwrites_the_input(make_media, force):
    src = make_media("v.mp4", seconds=4.0)
    before = src.read_bytes()
    with pytest.raises(ClipExistsError, match="entrada"):
        clips.cut(src, 1, 2, output=src, force=force)
    assert src.read_bytes() == before


@requires_ffmpeg
def test_output_without_extension_is_clear_error(make_media, tmp_path):
    src = make_media("v.mp4", seconds=4.0)
    with pytest.raises(ClipError, match="extensión"):
        clips.cut(src, 1, 2, output=tmp_path / "sin_extension")
    assert leftovers(tmp_path) == []


@requires_ffmpeg
def test_ffmpeg_failure_leaves_no_temp(make_media, monkeypatch):
    src = make_media("v.mp4", seconds=4.0)
    real_run = subprocess.run

    def fake_run(cmd, *args, **kwargs):
        if Path(cmd[0]).name == "ffmpeg" and "-ss" in cmd:
            return subprocess.CompletedProcess(cmd, 1, "", "Error while decoding\nboom")
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(clips.subprocess, "run", fake_run)
    with pytest.raises(ClipError, match="boom"):
        clips.cut(src, 1, 2)
    assert leftovers(src.parent) == []
    assert not src.with_name("v_00m01s-00m02s.mp4").exists()


@requires_ffmpeg
def test_not_a_video_is_clip_error(tmp_path):
    f = tmp_path / "falso.mp4"
    f.write_text("no soy video")
    with pytest.raises(ClipError, match="duración"):
        clips.cut(f, 0, 1)


@requires_ffmpeg
def test_missing_libx264_suggests_fast_mode(make_media, monkeypatch):
    src = make_media("v.mp4", seconds=4.0)
    monkeypatch.setattr(clips, "_has_encoder", lambda ffmpeg, name: False)
    with pytest.raises(ClipError, match="--rapido"):
        clips.cut(src, 1, 2)


@requires_ffmpeg
def test_odd_dimensions_exact_mode(tmp_path):
    src = tmp_path / "impar.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi",
                    "-i", "testsrc=size=63x63:rate=10:duration=3", "-c:v", "mpeg4", str(src)], check=True)
    clip = clips.cut(src, 0.5, 1.5)
    assert clip.is_file()
    assert duration(clip) == pytest.approx(1.0, abs=0.15)


@requires_ffmpeg
def test_audio_only_exact_mode(tmp_path):
    src = tmp_path / "nota.m4a"
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi",
                    "-i", "sine=frequency=440:duration=3", "-c:a", "aac", str(src)], check=True)
    clip = clips.cut(src, 0.5, 1.5)
    assert clip.suffix == ".mp4"
    assert probe(clip, "stream=codec_type") == ["audio"]


def test_public_exports():
    import transcriba

    assert {"cut", "parse_time"} <= set(transcriba.__all__)


def _default_mode():
    import os

    umask = os.umask(0)
    os.umask(umask)
    return 0o666 & ~umask


@requires_ffmpeg
def test_clip_gets_normal_file_permissions_not_private_temp_mode(make_media):
    src = make_media("v.mp4", seconds=4.0)
    clip = clips.cut(src, 1, 2)
    assert clip.stat().st_mode & 0o777 == _default_mode()


@requires_ffmpeg
@pytest.mark.parametrize("name", ["-video.mp4", "entrevista:p2.mp4"])
def test_relative_names_that_look_like_options_or_protocols(make_media, monkeypatch, name):
    src = make_media(name, seconds=4.0)
    monkeypatch.chdir(src.parent)
    clip = clips.cut(name, 1, 2)
    assert clip.is_file()


@pytest.mark.parametrize("start, end", [(float("nan"), 2), (0, float("nan")), (0, float("inf"))])
def test_non_finite_times_are_invalid(tmp_path, start, end):
    f = tmp_path / "v.mp4"
    f.write_bytes(b"x")
    with pytest.raises(InvalidRangeError):
        clips.cut(f, start, end)


@requires_ffmpeg
def test_no_clobber_when_another_process_creates_the_clip_meanwhile(make_media, monkeypatch):
    src = make_media("v.mp4", seconds=4.0)
    dest = src.with_name("v_00m01s-00m02s.mp4")
    real_run = subprocess.run

    def run_then_race(cmd, *args, **kwargs):
        result = real_run(cmd, *args, **kwargs)
        if Path(cmd[0]).name == "ffmpeg" and "-ss" in cmd:
            dest.write_bytes(b"del otro proceso")
        return result

    monkeypatch.setattr(clips.subprocess, "run", run_then_race)
    with pytest.raises(ClipExistsError):
        clips.cut(src, 1, 2)
    assert dest.read_bytes() == b"del otro proceso"
    assert leftovers(src.parent) == []


@requires_ffmpeg
def test_broken_symlink_at_output_is_not_replaced_without_force(make_media):
    src = make_media("v.mp4", seconds=4.0)
    dest = src.with_name("v_00m01s-00m02s.mp4")
    dest.symlink_to(src.parent / "no-existe.mp4")
    with pytest.raises(ClipExistsError):
        clips.cut(src, 1, 2)
    assert dest.is_symlink()


@requires_ffmpeg
def test_publish_failure_becomes_clip_error_without_leftovers(make_media, monkeypatch):
    src = make_media("v.mp4", seconds=4.0)

    def denied(*args, **kwargs):
        raise PermissionError("Operation not permitted")

    monkeypatch.setattr(clips.os, "link", denied)
    monkeypatch.setattr(clips.os, "replace", denied)
    with pytest.raises(ClipError, match="publicar"):
        clips.cut(src, 1, 2)
    assert leftovers(src.parent) == []


@requires_ffmpeg
def test_fast_mode_drops_data_streams(tmp_path):
    src = tmp_path / "iphone.mov"
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y",
                    "-f", "lavfi", "-i", "testsrc=size=64x64:rate=10:duration=3",
                    "-f", "lavfi", "-i", "sine=duration=3", "-shortest",
                    "-c:v", "mpeg4", "-c:a", "aac", "-timecode", "00:00:00:00", str(src)], check=True)
    assert "data" in probe(src, "stream=codec_type")
    clip = clips.cut(src, 0.5, 2, exact=False)
    assert "data" not in probe(clip, "stream=codec_type")


@requires_ffmpeg
def test_cut_does_not_touch_process_umask(make_media, monkeypatch):
    calls = []
    real_umask = clips.os.umask
    monkeypatch.setattr(clips.os, "umask", lambda m: calls.append(m) or real_umask(m))
    import transcriba._fs as fs
    monkeypatch.setattr(fs.os, "umask", lambda m: calls.append(m) or real_umask(m))
    src = make_media("v.mp4", seconds=4.0)
    clips.cut(src, 1, 2)
    assert calls == []
