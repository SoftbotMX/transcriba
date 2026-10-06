from __future__ import annotations

import argparse
import re
import sys
import unicodedata
from pathlib import Path

from .backends import MODELS
from .core import transcribe
from .errors import BackendNotInstalledError, TranscribaError

MEDIA_EXTS = frozenset({
    ".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".flv", ".wmv", ".mpg", ".mpeg",
    ".3gp", ".ts", ".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".wma",
})
FORMATS: tuple[str, ...] = ("txt", "srt", "vtt", "json")


def _formats(value: str) -> list[str]:
    fmts = [f.strip().lower() for f in value.split(",") if f.strip()]
    bad = [f for f in fmts if f not in FORMATS]
    if bad or not fmts:
        raise argparse.ArgumentTypeError(
            f"formato inválido: {', '.join(bad) or value!r}. Opciones: {', '.join(FORMATS)}."
        )
    return fmts


def _language(value: str) -> str | None:
    if value.lower() == "auto":
        return None
    if not re.fullmatch(r"[a-z]{2,3}", value):
        raise argparse.ArgumentTypeError(
            f"idioma inválido: {value!r}. Usa un código como es, en, pt, o 'auto'."
        )
    return value


def _key(path: Path) -> str:
    """Identidad de un archivo de salida como la ve el disco de macOS (sin mayúsculas, NFC)."""
    return unicodedata.normalize("NFC", str(path)).casefold()


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="transcriba", description="Transcribe videos y audios locales con Whisper."
    )
    p.add_argument("inputs", nargs="+", type=Path, help="archivos o carpetas (recursivo)")
    p.add_argument("--format", type=_formats, default=["txt", "srt"],
                   help="formatos separados por coma: txt,srt,vtt,json (default: txt,srt)")
    p.add_argument("--out", type=Path, help="carpeta de salida (default: junto a cada video)")
    p.add_argument("--model", choices=MODELS, default="large-v3-turbo")
    p.add_argument("--language", type=_language, default="es",
                   help="código de idioma o 'auto' (default: es)")
    p.add_argument("--backend", choices=("auto", "mlx", "faster"), default="auto")
    p.add_argument("--force", action="store_true", help="re-transcribir aunque ya exista la salida")
    return p


def _collect(inputs: list[Path]) -> tuple[list[tuple[Path, Path]], list[Path]]:
    """Devuelve ([(archivo, ruta relativa para --out)], [entradas inexistentes])."""
    found: list[tuple[Path, Path]] = []
    missing: list[Path] = []
    for item in inputs:
        if item.is_dir():
            for f in sorted(item.rglob("*")):
                if f.is_file() and f.suffix.lower() in MEDIA_EXTS:
                    found.append((f, f.relative_to(item)))
        elif item.is_file():
            found.append((item, Path(item.name)))
        else:
            missing.append(item)
    return found, missing


def _err(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    items, missing = _collect(args.inputs)

    errors = 0
    for m in missing:
        _err(f"✗ {m}: no existe")
        errors += 1
    if not items:
        if not missing:
            _err("No se encontraron videos ni audios en las rutas indicadas.")
        return 1

    planned: set[str] = set()
    total = len(items)
    for i, (src, rel) in enumerate(items, 1):
        base = (args.out / rel) if args.out else src
        outputs = {fmt: base.with_suffix(f".{fmt}") for fmt in args.format}
        keys = {_key(p) for p in outputs.values()}
        if planned & keys:
            _err(f"[{i}/{total}] ✗ {src}: su salida choca con otro archivo del lote; se omite")
            errors += 1
            continue
        planned.update(keys)

        if not args.force and all(p.exists() for p in outputs.values()):
            print(f"[{i}/{total}] ⏭  {src} (ya transcrito)", flush=True)
            continue

        print(f"[{i}/{total}] {src} …", flush=True)
        try:
            t = transcribe(src, language=args.language, model=args.model, backend=args.backend)
        except BackendNotInstalledError as e:
            _err(f"✗ {e}")
            return 1
        except TranscribaError as e:
            _err(f"   ✗ {e}")
            errors += 1
            continue

        try:
            for fmt, path in outputs.items():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(getattr(t, f"to_{fmt}")(), encoding="utf-8")
        except OSError as e:
            _err(f"   ✗ No se pudo escribir la salida de {src}: {e}")
            errors += 1
            continue
        print(f"   ✓ {t.duration:.0f} s de audio, {len(t.segments)} segmentos", flush=True)

    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
