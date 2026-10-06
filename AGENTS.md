# transcriba

Librería + CLI de transcripción local con Whisper (MLX en Apple Silicon, faster-whisper en Linux) y corte de clips por tiempos.
Spec: `docs/superpowers/specs/2026-10-06-transcriba-design.md`. Plan: `docs/superpowers/plans/2026-10-06-transcriba.md`. · Clips: `docs/superpowers/specs/2026-10-06-cortar-clips-design.md`.

## Carga de contexto
Al iniciar sesión, lee solo este archivo y el spec. No cargues el índice global de memoria.

## Comandos
- `uv sync --all-extras` — entorno (Python 3.12, fijado en `.python-version`)
- `uv run pytest` — suite rápida (sin modelos)
- `uv run pytest -m slow` — integración real con `tiny`
- `uv run transcriba --help`

## Reglas
- `clips.py` no depende de los backends ni de numpy: cortar no debe requerir un motor de Whisper.
- `import transcriba` no debe importar `mlx_whisper` ni `faster_whisper` (hay un test que lo vigila).
- Toda falla esperable lanza `TranscribaError` o subclase, con mensaje en español accionable.
- Lógica nueva entra por TDD; los tests rápidos usan backends falsos, nunca modelos reales.
- Fuera de alcance salvo decisión explícita: diarización, traducción, app web, servicio HTTP.

## Deuda anotada (decidida, no olvidada)
- Audio de horas: se carga entero en RAM (float32). Arreglo de fondo = transcribir por trozos con
  solape y unir timestamps; fuera del spec v0.1.
- Sin lock entre procesos concurrentes sobre la misma carpeta (ver README › Límites).

## Gotchas
- **faster-whisper recibe audio decodificado (numpy), no la ruta.** Con ruta usa PyAV, y
  faster-whisper 1.2.1 + PyAV 19 truena (`metadata_errors`). No "simplificar" a pasar la ruta.
- **iCloud / `.nosync`:** el proyecto vive en el Escritorio (iCloud). `.venv` → `.venv.nosync` y
  `.git` es un fichero `gitdir: .git.nosync`, como el resto de los repos de Softbot. Si el venv
  se sincroniza, iCloud marca `hidden` sus `.pth`, Python 3.12.13 los ignora y `transcriba` deja de
  importarse. Nunca recrear `.venv` como carpeta normal; usar `nosync .venv` o la receta del README.
  pytest no depende de eso (`pythonpath = ["src"]`).
