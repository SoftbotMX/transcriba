# transcriba — Diseño

Fecha: 2026-10-06 · Estado: aprobado en conversación, pendiente revisión del spec escrito

## Propósito

Librería Python para **transcribir videos y audios locales con Whisper, 100% offline**, pensada para ser consumida por otros proyectos de Softbot (prensai, Mesa Digital, etc.), con una CLI delgada encima para uso directo.

Debe correr en **dos entornos** con la misma interfaz:
- macOS Apple Silicon (máquina de desarrollo, M4 Pro) → acelerado con MLX.
- Linux x86_64 sin GPU (VPS Hostinger) → CPU con CTranslate2.

### Criterios de éxito
1. `transcribe("video.mp4")` devuelve texto y segmentos con tiempos en Mac y en Linux sin cambiar código.
2. La CLI transcribe un archivo o una carpeta completa y deja `.txt`/`.srt`/`.vtt`/`.json`.
3. Otro proyecto lo instala con `pip install "transcriba[faster] @ git+ssh://git@github.com/SoftbotMX/transcriba.git"`.
4. Sin llamadas de red salvo la descarga inicial del modelo.

### Supuestos
- Idioma por defecto: español (`language="es"`); `language=None` = autodetección.
- Repo privado en la org `SoftbotMX`.

## Fuera de alcance (YAGNI)
Diarización (quién habla), traducción, app web, servicio HTTP, GPU NVIDIA explícita (faster-whisper la soporta, pero no se prueba ni se documenta), timestamps por palabra.

## Interfaz pública

```python
from transcriba import transcribe, Transcript, Segment, TranscribaError

t: Transcript = transcribe(
    path,                       # str | Path — cualquier formato que ffmpeg lea
    language="es",              # str | None
    model="large-v3-turbo",     # tiny|base|small|medium|large-v3|large-v3-turbo
    backend="auto",             # auto|mlx|faster
    cache_dir=None,             # str | Path | None — dónde guardar modelos
)
t.text            # str, texto completo
t.segments        # list[Segment(start: float, end: float, text: str)]
t.language        # idioma detectado/usado
t.duration        # float, segundos de audio
t.to_txt() / t.to_srt() / t.to_vtt() / t.to_json()   # -> str
```

Todas las fallas esperables (ffmpeg ausente, archivo inexistente/sin audio, backend no instalado, modelo desconocido) lanzan `TranscribaError` (o subclase) con mensaje accionable.

## Arquitectura

```
src/transcriba/
  __init__.py      # exporta transcribe, Transcript, Segment, TranscribaError
  core.py          # transcribe(): orquesta audio -> backend -> Transcript
  audio.py         # extract_audio(path) -> context manager con WAV temporal
  models.py        # Segment, Transcript + formateadores txt/srt/vtt/json
  errors.py        # TranscribaError y subclases
  backends/
    __init__.py    # Backend (Protocol), get_backend(name) con selección auto
    mlx.py         # MlxBackend (mlx-whisper)
    faster.py      # FasterBackend (faster-whisper, int8 en CPU)
  cli.py           # entry point `transcriba`
tests/
```

### audio.py
Llama a `ffmpeg -nostdin -i <in> -vn -ac 1 -ar 16000 -f wav <tmp>` vía `subprocess`. Devuelve un context manager que borra el temporal al salir. Verifica `shutil.which("ffmpeg")` antes; si no está → `FFmpegNotFoundError`. Código de salida ≠ 0 → `AudioExtractionError` con las últimas líneas de stderr.

### backends
`Backend` Protocol: `transcribe(wav_path, *, language, model, cache_dir) -> tuple[list[Segment], str]` (segmentos, idioma).

Selección `auto`: `sys.platform == "darwin" and platform.machine() == "arm64"` y `mlx_whisper` importable → `mlx`; en otro caso → `faster`. Si el backend elegido no está instalado → `BackendNotInstalledError` indicando el extra a instalar (`transcriba[mlx]` / `transcriba[faster]`).

Mapeo de nombre de modelo → repo de Hugging Face vive en cada backend (MLX: `mlx-community/whisper-<name>`; faster-whisper: nombres nativos, que ya incluyen `large-v3-turbo`). Nombre desconocido → `UnknownModelError` listando los válidos.

Los imports pesados (`mlx_whisper`, `faster_whisper`) son **perezosos** (dentro del backend), para que importar `transcriba` sea instantáneo y no requiera ninguno.

Instancias de modelo de faster-whisper se cachean en memoria por `(model, cache_dir)` para no recargar en llamadas sucesivas del mismo proceso.

### cache de modelos
Por defecto el caché de Hugging Face (`~/.cache/huggingface/hub`, respeta `HF_HOME`). `cache_dir` lo sobreescribe. Tamaños aproximados: tiny ~75 MB, small ~480 MB, large-v3-turbo ~1.6 GB, large-v3 ~3.1 GB. Cada backend descarga su propio formato.

### models.py
- SRT: índice desde 1, `HH:MM:SS,mmm --> HH:MM:SS,mmm`, línea en blanco entre bloques.
- VTT: cabecera `WEBVTT`, `HH:MM:SS.mmm`.
- TXT: texto de los segmentos, uno por línea, sin tiempos.
- JSON: `{"language", "duration", "text", "segments": [{"start","end","text"}]}`, `ensure_ascii=False`.
- Texto de segmento con `strip()`; segmentos vacíos se omiten.

### cli.py
```
transcriba INPUT... [--format txt,srt,vtt,json] [--out DIR] [--model M]
                    [--language es|auto] [--backend auto|mlx|faster] [--force]
```
- INPUT: archivos o carpetas (carpetas se recorren recursivamente filtrando extensiones de video/audio comunes).
- Salida: `<nombre>.<fmt>` junto al original, o en `--out`.
- Salta archivos cuya salida ya existe (todos los formatos pedidos) salvo `--force`.
- Un archivo que falla no detiene el lote: se reporta y se continúa; código de salida 1 si hubo algún error.
- Default `--format txt,srt`.
- `argparse` (sin dependencias extra).

## Empaquetado
- `pyproject.toml` con hatchling, layout `src/`, Python ≥ 3.11, gestionado con `uv`.
- Extras: `mlx = ["mlx-whisper"]` (solo darwin/arm64 vía marker), `faster = ["faster-whisper"]`, `dev = ["pytest"]`.
- Script `transcriba = "transcriba.cli:main"`.
- Dependencia de sistema: `ffmpeg`.
- `AGENTS.md` canónico + symlink `CLAUDE.md`; `README.md` con instalación y uso.

## Pruebas
- Unitarias (rápidas, sin modelo): formateadores (tiempos en bordes: 0, >1 h, milisegundos redondeados), selección de backend (monkeypatch de plataforma/imports), errores de `audio.py` (ffmpeg ausente, archivo inválido), CLI con un `FakeBackend` (lote, skip, `--force`, fallo parcial → exit 1).
- Integración marcada `slow` (`pytest -m slow`): usa `tests/fixtures/hola.wav` (frase en español de ~3 s, generada una vez con `say -v Paulina` en macOS y commiteada, así corre igual en Linux), transcribe con `tiny` y verifica texto no vacío y segmentos ordenados. Corre por cada backend instalado.
