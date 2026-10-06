from __future__ import annotations

import argparse
import os
import re
import sys
import tempfile
import unicodedata
import warnings
from pathlib import Path

from . import clips
from .backends import MODELS
from .core import transcribe
from ._fs import publish
from .errors import BackendNotInstalledError, InvalidTimeError, TranscribaError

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
    """Identidad física de un archivo como la ve el disco de macOS: carpeta real
    (sin `..` ni symlinks), sin mayúsculas y en NFC."""
    real = path.parent.resolve() / path.name
    return unicodedata.normalize("NFC", str(real)).casefold()


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="transcriba",
        description="Transcribe videos y audios locales con Whisper. Para cortar clips: transcriba cortar --help",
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
    """Devuelve ([(archivo, ruta relativa para --out)], [entradas inexistentes]).

    Con varias carpetas, la ruta relativa conserva el nombre de cada una para que
    `--out` no las mezcle. Un archivo que llega dos veces se procesa una sola.
    """
    found: list[tuple[Path, Path]] = []
    missing: list[Path] = []
    seen: set[Path] = set()

    def add(f: Path, rel: Path) -> None:
        real = f.resolve()
        if real not in seen:
            seen.add(real)
            found.append((f, rel))

    for item in inputs:
        if item.is_dir():
            prefix = Path(item.resolve().name) if len(inputs) > 1 else Path()
            for f in sorted(item.rglob("*")):
                # ._* = metadatos AppleDouble que macOS deja en discos exFAT/FAT
                if f.is_file() and f.suffix.lower() in MEDIA_EXTS and not f.name.startswith("._"):
                    add(f, prefix / f.relative_to(item))
        elif item.is_file():
            add(item, Path(item.name))
        else:
            missing.append(item)
    return found, missing


def _write_atomic(path: Path, content: str) -> None:
    """Un corte a media escritura no debe dejar una salida truncada que luego pase por 'ya transcrita'."""
    # Nombre único con creación exclusiva: no sigue un symlink plantado ni choca con otro proceso.
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
        publish(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _err(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _range(value: str) -> tuple[float, float]:
    parts = value.split("-")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(
            f"rango inválido: {value!r}. Usa INICIO-FIN, p. ej. 01:23-02:10."
        )
    try:
        return clips.parse_time(parts[0]), clips.parse_time(parts[1])
    except InvalidTimeError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def _main_cortar(argv: list[str]) -> int:
    p = argparse.ArgumentParser(
        prog="transcriba cortar", description="Corta segmentos de un video por tiempos."
    )
    p.add_argument("video", type=Path)
    p.add_argument("rangos", nargs="+", type=_range, metavar="RANGO",
                   help="INICIO-FIN, p. ej. 01:23-02:10 o 83-130.5")
    p.add_argument("--rapido", action="store_true",
                   help="copia sin re-codificar: inmediato, pero puede arrancar en el keyframe anterior")
    p.add_argument("--out", type=Path, help="carpeta para los clips (default: junto al video)")
    p.add_argument("--force", action="store_true", help="sobrescribir clips existentes")
    args = p.parse_args(argv)

    errors = 0
    total = len(args.rangos)
    try:
        for i, (start, end) in enumerate(args.rangos, 1):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                try:
                    clip = clips._cut(args.video, start, end, output=None, out_dir=args.out,
                                      exact=not args.rapido, force=args.force)
                except TranscribaError as e:
                    _err(f"[{i}/{total}] ✗ {e}")
                    errors += 1
                    continue
            for w in caught:
                _err(f"[{i}/{total}] ⚠ {w.message}")
            print(f"[{i}/{total}] ✓ {clip}", flush=True)
    except KeyboardInterrupt:
        _err("\nInterrumpido.")
        return 130
    return 1 if errors else 0


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if argv and argv[0] == "cortar":
        return _main_cortar(argv[1:])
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

    # Salidas ya ocupadas en esta corrida (escritas o existentes); un archivo que falla no reserva nada.
    planned: set[str] = set()
    inputs = {_key(src) for src, _ in items}
    total = len(items)
    try:
        for i, (src, rel) in enumerate(items, 1):
            base = (args.out / rel) if args.out else src
            outputs = {fmt: base.with_suffix(f".{fmt}") for fmt in args.format}
            keys = {_key(p) for p in outputs.values()}
            if inputs & keys:
                _err(f"[{i}/{total}] ✗ {src}: la salida sobrescribiría un archivo de entrada; se omite")
                errors += 1
                continue
            if planned & keys:
                _err(f"[{i}/{total}] ✗ {src}: su salida choca con otro archivo del lote; se omite")
                errors += 1
                continue

            # Sin --force solo se escriben los formatos que faltan: una salida existente
            # (quizá corregida a mano) no se toca.
            if not args.force:
                outputs = {fmt: p for fmt, p in outputs.items() if not p.is_file()}
                if not outputs:
                    planned.update(keys)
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

            rendered = {path: getattr(t, f"to_{fmt}")() for fmt, path in outputs.items()}
            try:
                for path, content in rendered.items():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    _write_atomic(path, content)
            except OSError as e:
                _err(f"   ✗ No se pudo escribir la salida de {src}: {e}")
                errors += 1
                continue
            planned.update(keys)
            print(f"   ✓ {t.duration:.0f} s de audio, {len(t.segments)} segmentos", flush=True)
    except KeyboardInterrupt:
        _err("\nInterrumpido.")
        return 130

    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
