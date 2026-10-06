class TranscribaError(Exception):
    """Error base de transcriba. Toda falla esperable hereda de aquí."""


class InputNotFoundError(TranscribaError):
    pass


class FFmpegNotFoundError(TranscribaError):
    pass


class AudioExtractionError(TranscribaError):
    pass


class BackendNotInstalledError(TranscribaError):
    pass


class UnknownModelError(TranscribaError):
    pass


class TranscriptionError(TranscribaError):
    pass


class InvalidTimeError(TranscribaError):
    pass


class InvalidRangeError(TranscribaError):
    pass


class ClipExistsError(TranscribaError):
    pass


class ClipError(TranscribaError):
    pass
