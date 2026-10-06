import pytest

from transcriba import cli
from transcriba.errors import AudioExtractionError, BackendNotInstalledError
from transcriba.models import Segment, Transcript


@pytest.fixture
def fake(monkeypatch):
    calls = []

    def _transcribe(path, language, model, backend):
        calls.append(dict(path=path, language=language, model=model, backend=backend))
        if "roto" in path.name:
            raise AudioExtractionError(f"No se pudo extraer el audio de {path}")
        return Transcript([Segment(0, 1, f"texto de {path.stem}")], "es", 1.0)

    monkeypatch.setattr(cli, "transcribe", _transcribe)
    return calls


def touch(p):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x")
    return p


def test_single_file_default_formats(tmp_path, fake):
    v = touch(tmp_path / "clip.mp4")
    assert cli.main([str(v)]) == 0
    assert (tmp_path / "clip.txt").read_text(encoding="utf-8") == "texto de clip\n"
    assert (tmp_path / "clip.srt").exists()
    assert not (tmp_path / "clip.vtt").exists()
    assert fake[0]["language"] == "es"
    assert fake[0]["model"] == "large-v3-turbo"
    assert fake[0]["backend"] == "auto"


def test_folder_is_recursive_and_ignores_non_media(tmp_path, fake):
    touch(tmp_path / "a.mp4")
    touch(tmp_path / "sub" / "b.MOV")
    touch(tmp_path / "notas.pdf")
    assert cli.main([str(tmp_path), "--format", "vtt"]) == 0
    assert (tmp_path / "a.vtt").exists()
    assert (tmp_path / "sub" / "b.vtt").exists()
    assert len(fake) == 2


def test_skips_already_transcribed_unless_force(tmp_path, fake):
    v = touch(tmp_path / "clip.mp4")
    cli.main([str(v)])
    cli.main([str(v)])
    assert len(fake) == 1
    cli.main([str(v), "--force"])
    assert len(fake) == 2


def test_partial_failure_continues_and_exits_1(tmp_path, fake):
    touch(tmp_path / "1-roto.mp4")
    touch(tmp_path / "2-bien.mp4")
    assert cli.main([str(tmp_path)]) == 1
    assert (tmp_path / "2-bien.txt").exists()
    assert not (tmp_path / "1-roto.txt").exists()


def test_out_dir_mirrors_folder_structure(tmp_path, fake):
    src = tmp_path / "src"
    touch(src / "x" / "clip.mp4")
    out = tmp_path / "out"
    assert cli.main([str(src), "--out", str(out), "--format", "json"]) == 0
    assert (out / "x" / "clip.json").exists()


def test_output_collision_is_reported_not_overwritten(tmp_path, fake):
    touch(tmp_path / "video.mov")
    touch(tmp_path / "video.mp4")
    assert cli.main([str(tmp_path)]) == 1
    assert len(fake) == 1
    assert (tmp_path / "video.txt").read_text(encoding="utf-8") == "texto de video\n"


def test_missing_input_exits_1(tmp_path, fake, capsys):
    assert cli.main([str(tmp_path / "nada.mp4")]) == 1
    assert "nada.mp4" in capsys.readouterr().err


def test_language_auto_means_none(tmp_path, fake):
    v = touch(tmp_path / "clip.mp4")
    cli.main([str(v), "--language", "auto"])
    assert fake[0]["language"] is None


def test_invalid_format_is_usage_error(tmp_path, fake):
    v = touch(tmp_path / "clip.mp4")
    with pytest.raises(SystemExit) as e:
        cli.main([str(v), "--format", "docx"])
    assert e.value.code == 2


def test_backend_not_installed_aborts_batch(tmp_path, monkeypatch, capsys):
    calls = []

    def _boom(path, language, model, backend):
        calls.append(path)
        raise BackendNotInstalledError('pip install "transcriba[mlx]"')

    monkeypatch.setattr(cli, "transcribe", _boom)
    touch(tmp_path / "a.mp4")
    touch(tmp_path / "b.mp4")
    assert cli.main([str(tmp_path), "--backend", "mlx"]) == 1
    assert len(calls) == 1
    assert "transcriba[mlx]" in capsys.readouterr().err


def test_empty_folder_exits_1(tmp_path, fake, capsys):
    assert cli.main([str(tmp_path)]) == 1
    assert "No se encontraron" in capsys.readouterr().err


def test_collision_ignores_case_like_the_macos_filesystem(tmp_path, fake):
    touch(tmp_path / "Video.mp4")
    touch(tmp_path / "video.mov")
    assert cli.main([str(tmp_path)]) == 1
    assert len(fake) == 1


def test_write_failure_is_reported_and_batch_continues(tmp_path, fake, capsys):
    touch(tmp_path / "src" / "a.mp4")
    touch(tmp_path / "src" / "b.mp4")
    out = touch(tmp_path / "soy-un-archivo")  # --out apunta a un archivo: mkdir falla
    assert cli.main([str(tmp_path / "src"), "--out", str(out)]) == 1
    assert len(fake) == 2
    assert "No se pudo escribir" in capsys.readouterr().err


def test_invalid_language_is_usage_error(tmp_path, fake):
    v = touch(tmp_path / "clip.mp4")
    with pytest.raises(SystemExit) as e:
        cli.main([str(v), "--language", "español"])
    assert e.value.code == 2
    assert fake == []
