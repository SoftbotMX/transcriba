"""Transcripción local de videos y audios con Whisper."""

from .clips import cut, parse_time
from .core import transcribe
from .errors import TranscribaError
from .models import Segment, Transcript

__all__ = ["transcribe", "Transcript", "Segment", "TranscribaError", "cut", "parse_time"]
