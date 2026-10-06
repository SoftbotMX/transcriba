from __future__ import annotations

import json
from dataclasses import dataclass


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    text: str


def _timestamp(seconds: float, sep: str) -> str:
    ms = max(0, round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


@dataclass
class Transcript:
    segments: list[Segment]
    language: str | None
    duration: float

    def __post_init__(self) -> None:
        self.segments = [
            Segment(s.start, s.end, s.text.strip()) for s in self.segments if s.text.strip()
        ]

    @property
    def text(self) -> str:
        return " ".join(s.text for s in self.segments)

    def to_txt(self) -> str:
        return "".join(f"{s.text}\n" for s in self.segments)

    def to_srt(self) -> str:
        blocks = [
            f"{i}\n{_timestamp(s.start, ',')} --> {_timestamp(s.end, ',')}\n{s.text}\n"
            for i, s in enumerate(self.segments, 1)
        ]
        return "\n".join(blocks)

    def to_vtt(self) -> str:
        blocks = [
            f"{_timestamp(s.start, '.')} --> {_timestamp(s.end, '.')}\n{s.text}\n"
            for s in self.segments
        ]
        return "WEBVTT\n" + "".join(f"\n{b}" for b in blocks)

    def to_json(self) -> str:
        return json.dumps(
            {
                "language": self.language,
                "duration": self.duration,
                "text": self.text,
                "segments": [
                    {"start": s.start, "end": s.end, "text": s.text} for s in self.segments
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
