"""Transcripción local de videos y audios con Whisper."""

from .core import transcribe
from .errors import TranscribaError
from .models import Segment, Transcript

__all__ = ["transcribe", "Transcript", "Segment", "TranscribaError"]
