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
