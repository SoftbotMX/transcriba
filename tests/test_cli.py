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


def test_interrupt_while_rendering_leaves_no_partial_outputs(tmp_path, monkeypatch):
    def _transcribe(path, language, model, backend):
        t = Transcript([Segment(0, 1, "hola")], "es", 1.0)
        def boom():
            raise KeyboardInterrupt
        t.to_srt = boom
        return t

    monkeypatch.setattr(cli, "transcribe", _transcribe)
    v = touch(tmp_path / "clip.mp4")
    assert cli.main([str(v)]) == 130
    assert sorted(p.name for p in tmp_path.iterdir()) == ["clip.mp4"]


def test_interrupt_while_transcribing_exits_130(tmp_path, monkeypatch, capsys):
    def _transcribe(path, language, model, backend):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "transcribe", _transcribe)
    v = touch(tmp_path / "clip.mp4")
    assert cli.main([str(v)]) == 130
    assert "Interrumpido" in capsys.readouterr().err


def test_same_file_given_twice_is_transcribed_once(tmp_path, fake):
    v = touch(tmp_path / "v.mp4")
    assert cli.main([str(tmp_path), str(v)]) == 0
    assert len(fake) == 1


def test_out_with_several_folders_keeps_them_apart(tmp_path, fake):
    touch(tmp_path / "a" / "x.mp4")
    touch(tmp_path / "b" / "x.mp4")
    out = tmp_path / "o"
    assert cli.main([str(tmp_path / "a"), str(tmp_path / "b"), "--out", str(out)]) == 0
    assert (out / "a" / "x.txt").exists()
    assert (out / "b" / "x.txt").exists()


def test_failed_file_does_not_block_its_collision_twin(tmp_path, monkeypatch):
    calls = []

    def _transcribe(path, language, model, backend):
        calls.append(path.name)
        if path.suffix == ".mov":
            raise AudioExtractionError("sin audio")
        return Transcript([Segment(0, 1, "desde mp4")], "es", 1.0)

    monkeypatch.setattr(cli, "transcribe", _transcribe)
    touch(tmp_path / "video.mov")
    touch(tmp_path / "video.mp4")
    assert cli.main([str(tmp_path)]) == 1
    assert calls == ["video.mov", "video.mp4"]
    assert (tmp_path / "video.txt").read_text(encoding="utf-8") == "desde mp4\n"


def test_appledouble_files_are_ignored(tmp_path, fake):
    touch(tmp_path / "video.mp4")
    touch(tmp_path / "._video.mp4")
    assert cli.main([str(tmp_path)]) == 0
    assert [c["path"].name for c in fake] == ["video.mp4"]


@pytest.mark.parametrize("force", [False, True])
def test_output_that_would_overwrite_an_input_is_refused(tmp_path, fake, force):
    media = tmp_path / "grabacion.txt"  # medio legible por ffmpeg con extensión de salida
    media.write_bytes(b"original")
    argv = [str(media)] + (["--force"] if force else [])
    assert cli.main(argv) == 1
    assert media.read_bytes() == b"original"
    assert fake == []


def test_atomic_write_does_not_follow_a_planted_temp_symlink(tmp_path, fake):
    v = tmp_path / "clip.mp4"
    v.write_bytes(b"video")
    (tmp_path / ".clip.txt.tmp").symlink_to(v)
    assert cli.main([str(v)]) == 0
    assert v.read_bytes() == b"video"
    assert (tmp_path / "clip.txt").read_text(encoding="utf-8") == "texto de clip\n"


def test_collision_compares_physical_paths_not_spelling(tmp_path, fake, monkeypatch):
    touch(tmp_path / "media" / "interview.mp3")
    touch(tmp_path / "media" / "interview.wav")
    monkeypatch.chdir(tmp_path)
    assert cli.main(["media/interview.mp3", str(tmp_path / "media" / "interview.wav")]) == 1
    assert len(fake) == 1


def test_existing_outputs_are_kept_without_force(tmp_path, fake):
    v = touch(tmp_path / "clip.mp4")
    (tmp_path / "clip.txt").write_text("corregido a mano\n", encoding="utf-8")
    assert cli.main([str(v)]) == 0
    assert (tmp_path / "clip.txt").read_text(encoding="utf-8") == "corregido a mano\n"
    assert (tmp_path / "clip.srt").exists()
    assert cli.main([str(v), "--force"]) == 0
    assert (tmp_path / "clip.txt").read_text(encoding="utf-8") == "texto de clip\n"


def test_directories_named_like_outputs_are_not_treated_as_done(tmp_path, fake, capsys):
    v = touch(tmp_path / "clip.mp4")
    (tmp_path / "clip.txt").mkdir()
    (tmp_path / "clip.srt").mkdir()
    assert cli.main([str(v)]) == 1
    assert "ya transcrito" not in capsys.readouterr().out


def test_outputs_get_normal_file_permissions(tmp_path, fake):
    import os

    umask = os.umask(0)
    os.umask(umask)
    v = touch(tmp_path / "clip.mp4")
    assert cli.main([str(v)]) == 0
    assert (tmp_path / "clip.txt").stat().st_mode & 0o777 == 0o666 & ~umask
