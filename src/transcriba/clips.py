from __future__ import annotations

import re

from .errors import InvalidTimeError

# [[HH:]MM:]SS[.fracción|,fracción]
_TIME = re.compile(r"(?:(?:(\d+):)?(\d+):)?(\d+)(?:[.,](\d+))?")


def parse_time(text: str) -> float:
    """'83', '1:23.5', '01:02:03,250' → segundos."""
    m = _TIME.fullmatch(text.strip())
    if not m:
        raise InvalidTimeError(
            f"Tiempo inválido: {text!r}. Usa SS, MM:SS o HH:MM:SS, con milésimas opcionales (1:23.5)."
        )
    hours, minutes, seconds, frac = m.groups()
    h = int(hours) if hours else 0
    mi = int(minutes) if minutes else 0
    s = int(seconds)
    if (minutes is not None and s >= 60) or (hours is not None and mi >= 60):
        raise InvalidTimeError(f"Tiempo inválido: {text!r}. Minutos y segundos van de 00 a 59.")
    return h * 3600 + mi * 60 + s + (float(f"0.{frac}") if frac else 0.0)


def _label(seconds: float) -> str:
    """Tiempo para nombres de archivo: 01m23s, 01m23.5s, 1h02m03s."""
    ms_total = round(seconds * 1000)
    h, rem = divmod(ms_total, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    sec = f"{s:02d}" + (f".{ms:03d}".rstrip("0") if ms else "")
    return (f"{h}h" if h else "") + f"{m:02d}m{sec}s"
