import pytest

from transcriba import cli
from tests.conftest import requires_ffmpeg

pytestmark = requires_ffmpeg


def test_two_ranges_make_two_clips(make_media):
    src = make_media("v.mp4", seconds=4.0)
    assert cli.main(["cortar", str(src), "0:01-0:02", "2-3.5"]) == 0
    assert src.with_name("v_00m01s-00m02s.mp4").is_file()
    assert src.with_name("v_00m02s-00m03.5s.mp4").is_file()


def test_bad_range_does_not_stop_the_rest(make_media, capsys):
    src = make_media("v.mp4", seconds=4.0)
    assert cli.main(["cortar", str(src), "10-12", "1-2"]) == 1
    assert src.with_name("v_00m01s-00m02s.mp4").is_file()
    assert "fuera del video" in capsys.readouterr().err


@pytest.mark.parametrize("rango", ["1:75-2:00", "abc", "1-2-3", "5"])
def test_malformed_range_is_usage_error_and_cuts_nothing(make_media, rango):
    src = make_media("v.mp4", seconds=4.0)
    with pytest.raises(SystemExit) as e:
        cli.main(["cortar", str(src), "1-2", rango])
    assert e.value.code == 2
    assert sorted(p.name for p in src.parent.iterdir()) == ["v.mp4"]


def test_out_dir_and_fast_mode_keep_container(make_media, tmp_path):
    src = make_media("v.mkv", seconds=4.0)
    out = tmp_path / "clips"
    assert cli.main(["cortar", str(src), "1-2", "--rapido", "--out", str(out)]) == 0
    assert (out / "v_00m01s-00m02s.mkv").is_file()


def test_existing_clip_needs_force(make_media):
    src = make_media("v.mp4", seconds=4.0)
    assert cli.main(["cortar", str(src), "1-2"]) == 0
    assert cli.main(["cortar", str(src), "1-2"]) == 1
    assert cli.main(["cortar", str(src), "1-2", "--force"]) == 0


def test_end_beyond_video_warns_and_succeeds(make_media, capsys):
    src = make_media("v.mp4", seconds=4.0)
    assert cli.main(["cortar", str(src), "3-10"]) == 0
    assert "se recorta" in capsys.readouterr().err


def test_interrupt_exits_130(make_media, monkeypatch, capsys):
    src = make_media("v.mp4", seconds=4.0)

    def boom(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli.clips, "_cut", boom)
    assert cli.main(["cortar", str(src), "1-2"]) == 130
    assert "Interrumpido" in capsys.readouterr().err
