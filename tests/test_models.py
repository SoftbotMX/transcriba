import json

from transcriba.models import Segment, Transcript


def make(*segs, language="es", duration=10.0):
    return Transcript(segments=[Segment(*s) for s in segs], language=language, duration=duration)


def test_strips_text_and_drops_empty_segments():
    t = make((0, 1, "  Hola  "), (1, 2, "   "), (2, 3, "mundo"))
    assert [s.text for s in t.segments] == ["Hola", "mundo"]
    assert t.text == "Hola mundo"


def test_to_txt_one_segment_per_line():
    t = make((0, 1, "Hola"), (1, 2, "mundo"))
    assert t.to_txt() == "Hola\nmundo\n"


def test_to_srt():
    t = make((0, 1.5, "Hola"), (1.5, 3.25, "mundo"))
    assert t.to_srt() == (
        "1\n00:00:00,000 --> 00:00:01,500\nHola\n\n"
        "2\n00:00:01,500 --> 00:00:03,250\nmundo\n"
    )


def test_to_vtt():
    t = make((0, 1.5, "Hola"))
    assert t.to_vtt() == "WEBVTT\n\n00:00:00.000 --> 00:00:01.500\nHola\n"


def test_timestamps_over_one_hour_and_rounding_carry():
    t = make((3725.042, 3725.9996, "tarde"))
    assert "01:02:05,042 --> 01:02:06,000" in t.to_srt()
    t2 = make((59.9996, 60.0, "x"))
    assert t2.to_srt().splitlines()[1] == "00:01:00,000 --> 00:01:00,000"


def test_negative_time_clamped_to_zero():
    t = make((-0.01, 1, "x"))
    assert t.to_srt().splitlines()[1].startswith("00:00:00,000")


def test_empty_transcript_outputs_are_valid():
    t = make()
    assert t.text == ""
    assert t.to_txt() == ""
    assert t.to_srt() == ""
    assert t.to_vtt() == "WEBVTT\n"
    assert json.loads(t.to_json())["segments"] == []


def test_to_json_keeps_accents():
    t = make((0, 1, "Canción ñandú"), language="es", duration=1.0)
    raw = t.to_json()
    assert "Canción ñandú" in raw
    data = json.loads(raw)
    assert data == {
        "language": "es",
        "duration": 1.0,
        "text": "Canción ñandú",
        "segments": [{"start": 0, "end": 1, "text": "Canción ñandú"}],
    }
