# transcriba

Librería y CLI para trabajar con videos y audios **locales y offline**:

- **Transcribir** con Whisper → texto, segmentos con tiempos y archivos `.txt` / `.srt` / `.vtt` / `.json`.
- **Cortar clips** por tiempos → archivos de video listos para publicar.

Usa MLX en Macs con Apple Silicon y faster-whisper (CPU) en Linux, con la misma interfaz.
Nada sale de la máquina salvo la descarga inicial del modelo.

## Contenido
- [Requisitos](#requisitos)
- [Instalación](#instalación)
- [Transcribir — librería](#transcribir--librería)
- [Transcribir — CLI](#transcribir--cli)
- [Cortar clips — librería](#cortar-clips--librería)
- [Cortar clips — CLI](#cortar-clips--cli)
- [Errores](#errores)
- [Modelos y caché](#modelos-y-caché)
- [Rendimiento](#rendimiento)
- [Límites conocidos](#límites-conocidos)
- [Desarrollo](#desarrollo)

## Requisitos
- Python ≥ 3.11
- `ffmpeg` y `ffprobe` en el PATH (`brew install ffmpeg` / `apt install ffmpeg`).
  El corte exacto necesita un ffmpeg con `libx264` (el de Homebrew y el de Debian/Ubuntu lo traen).

## Instalación
En otro proyecto, elige el motor según la máquina:
```bash
# Mac Apple Silicon
pip install "transcriba[mlx] @ git+ssh://git@github.com/SoftbotMX/transcriba.git"
# Linux / VPS / cualquier CPU
pip install "transcriba[faster] @ git+ssh://git@github.com/SoftbotMX/transcriba.git"
```
Cortar clips no necesita ningún motor: con el paquete base y ffmpeg basta.

## Transcribir — librería
```python
from transcriba import transcribe, Transcript, Segment, TranscribaError

t: Transcript = transcribe(
    "entrevista.mp4",          # cualquier formato que ffmpeg lea (video o audio)
    language="es",             # código de idioma; None = autodetectar
    model="large-v3-turbo",    # tiny | base | small | medium | large-v3 | large-v3-turbo
    backend="auto",            # auto | mlx | faster
    cache_dir=None,            # carpeta para los modelos (default: caché de Hugging Face)
)

t.text          # texto completo
t.language      # idioma usado o detectado
t.duration      # segundos de audio
t.segments      # [Segment(start=0.0, end=5.56, text="..."), ...]

t.to_txt()      # un segmento por línea
t.to_srt()      # subtítulos SRT
t.to_vtt()      # subtítulos WebVTT
t.to_json()     # {"language", "duration", "text", "segments": [{"start","end","text"}]}
```
- `backend="auto"` usa MLX en Apple Silicon si está instalado; si no, faster-whisper.
- El audio se extrae con ffmpeg a WAV mono de 16 kHz en un temporal que se borra al terminar.
- Un audio en silencio da una transcripción vacía válida (sin excepción).
- `import transcriba` es instantáneo: los motores se cargan solo al transcribir.

## Transcribir — CLI
```
transcriba ENTRADA... [--format txt,srt,vtt,json] [--out DIR] [--model M]
                      [--language es|auto] [--backend auto|mlx|faster] [--force]
```
```bash
transcriba video.mp4                          # deja video.txt y video.srt junto al video
transcriba carpeta/ --format srt,vtt,json     # recursivo
transcriba a/ b/ --out salidas/               # → salidas/a/... y salidas/b/...
transcriba x.mp4 --language auto --model large-v3 --backend faster
transcriba carpeta/ --force                   # re-transcribe aunque ya existan salidas
```
| Opción | Default | Qué hace |
|---|---|---|
| `ENTRADA...` | — | Archivos o carpetas. Las carpetas se recorren de forma recursiva. |
| `--format` | `txt,srt` | Formatos de salida separados por coma. |
| `--out` | junto al original | Carpeta de salida. Con varias carpetas de entrada, conserva el nombre de cada una. |
| `--model` | `large-v3-turbo` | Modelo de Whisper. |
| `--language` | `es` | Código de 2–3 letras o `auto`. |
| `--backend` | `auto` | Motor a usar. |
| `--force` | no | Sobrescribe salidas existentes. |

Comportamiento:
- **Nunca pisa lo que ya existe** sin `--force`: si `video.txt` existe (quizá corregido a mano) y falta `video.srt`, solo genera el `.srt`. Si existen todos, lo salta ("ya transcrito").
- **Nunca sobrescribe una entrada**: si una salida coincidiría con un archivo de entrada (p. ej. un medio llamado `x.txt`), se rechaza aun con `--force`.
- **Colisiones**: dos entradas que darían la misma salida (`video.mp4` y `video.mov`; o nombres que solo cambian en mayúsculas) → la segunda se reporta y se omite.
- Un archivo que falla se reporta y **el lote sigue**. Un archivo repetido se procesa una sola vez.
- Se ignoran los `._*` que macOS deja en discos externos.
- Extensiones reconocidas en carpetas: mp4, mov, mkv, avi, webm, m4v, flv, wmv, mpg, mpeg, 3gp, ts, mp3, wav, m4a, aac, flac, ogg, opus, wma.
- Códigos de salida: `0` todo bien · `1` algún archivo falló · `2` argumentos inválidos · `130` Ctrl-C (sin salidas a medias).

## Cortar clips — librería
```python
from transcriba import cut, parse_time

clip = cut(
    "entrevista.mp4",
    start=83.0,          # segundos (float)
    end=130.0,
    output=None,         # ruta exacta del clip; None = <video>_01m23s-02m10s.mp4 junto al video
    exact=True,          # False = modo rápido
    force=False,         # True = sobrescribe un clip existente
)                        # → Path del clip

# Encadenado con la transcripción:
t = transcribe("entrevista.mp4")
for i, seg in enumerate(t.segments):
    if "crimen organizado" in seg.text:
        cut("entrevista.mp4", start=seg.start, end=seg.end, output=f"clips/cita-{i}.mp4")

parse_time("83")             # 83.0
parse_time("1:23.5")         # 83.5
parse_time("01:02:03,250")   # 3723.25
```
| Modo | Cómo | Precisión | Velocidad | Salida |
|---|---|---|---|---|
| `exact=True` (default) | Re-codifica a H.264 (crf 18) + AAC | Al cuadro | Segundos por minuto de clip | Siempre `.mp4` |
| `exact=False` | Copia sin re-codificar | Arranca en el keyframe anterior (puede ser varios segundos antes) | Inmediato, sin pérdida | Mismo formato que el original |

Reglas:
- Un clip por llamada; para varios, itera.
- `start ≥ 0` y `end > start` (valores finitos). Si `start` cae fuera del video → error. Si `end` pasa la duración → se recorta a la duración con un `warnings.warn`.
- Nunca sobrescribe el video de entrada (ni con `force`). Sin `force` tampoco pisa un clip existente, aunque otro proceso lo cree mientras se corta.
- `output` necesita extensión; las carpetas intermedias se crean solas.
- Videos de iPhone o drones en modo rápido: se descartan sus pistas de metadatos (no se pueden copiar).
- Videos con dimensiones impares y entradas solo de audio funcionan en modo exacto.

## Cortar clips — CLI
```
transcriba cortar VIDEO RANGO... [--rapido] [--out DIR] [--force]
```
```bash
transcriba cortar entrevista.mp4 01:23-02:10 04:05-04:40
transcriba cortar entrevista.mp4 83-130.5 --rapido --out clips/
transcriba cortar entrevista.mp4 1:02:03-1:02:30 --force
```
- `RANGO` = `INICIO-FIN` con tiempos `SS`, `MM:SS` o `HH:MM:SS` y milésimas opcionales (`.5` o `,500`).
- Un rango mal escrito es error de uso (exit 2) y no se corta nada. Un rango que falla al cortar (p. ej. fuera del video) se reporta y se sigue con los demás (exit 1).
- `--out DIR` guarda los clips con su nombre por defecto dentro de esa carpeta.

## Errores
Todas las fallas esperables lanzan una subclase de `TranscribaError` (exportada en `transcriba`; las subclases viven en `transcriba.errors`), con mensaje en español que dice qué hacer:

| Error | Cuándo |
|---|---|
| `InputNotFoundError` | El archivo no existe. |
| `FFmpegNotFoundError` | No hay ffmpeg/ffprobe en el PATH. |
| `AudioExtractionError` | ffmpeg no pudo extraer audio (sin pista de audio, archivo dañado, sin carpeta temporal). |
| `BackendNotInstalledError` | El motor pedido no está instalado (indica el extra a instalar). |
| `UnknownModelError` | Nombre de modelo inválido. |
| `TranscriptionError` | El motor falló (idioma no soportado, descarga del modelo sin red…). |
| `InvalidTimeError` | Un tiempo escrito no se pudo interpretar (`parse_time`). |
| `InvalidRangeError` | Rango inválido o fuera del video. |
| `ClipExistsError` | El clip ya existe, o la salida es el propio video de entrada. |
| `ClipError` | ffmpeg no pudo cortar o publicar el clip (incluye falta de `libx264`). |

## Modelos y caché
| Modelo | Disco aprox. |
|---|---|
| tiny | 75 MB |
| base | 145 MB |
| small | 480 MB |
| medium | 1.5 GB |
| **large-v3-turbo** (default) | 1.6 GB |
| large-v3 | 3.1 GB |

Se descargan una vez al caché de Hugging Face (`~/.cache/huggingface/hub`, o `HF_HOME`),
o a `cache_dir`. Cada motor descarga su propio formato. En RAM, `large-v3-turbo` usa unos 2–3 GB.

## Rendimiento
Medido en un Mac M4 Pro con un video real de 5 min 39 s:
- Transcripción con `large-v3-turbo` (MLX): **11.6 s** (~29× tiempo real), con el modelo ya en caché.
- Corte exacto de dos clips (17 s y 30 s): **~1.2 s** en total.

## Límites conocidos
- **Memoria:** el audio completo se carga en RAM como float32 (~230 MB por hora) además del modelo.
  En un VPS de 4 GB, más de ~6 horas en un solo archivo puede agotar la memoria; conviene partir el video
  (por ejemplo con `transcriba cortar`).
- **Concurrencia:** dos procesos sobre la misma carpeta no se coordinan. No corrompen archivos ni,
  sin `--force`, se pisan entre sí; pero pueden hacer el mismo trabajo dos veces.
- **Fuera de alcance:** diarización (quién habla), traducción, timestamps por palabra, subtítulos dentro del clip.

## Desarrollo
```bash
uv sync --all-extras
uv run pytest            # suite rápida (sin modelos)
uv run pytest -m slow    # integración real con el modelo tiny
uv run transcriba --help
uv run transcriba cortar --help
```
Estructura:
```
src/transcriba/
  core.py        transcribe()
  audio.py       extracción de audio con ffmpeg
  backends/      mlx.py, faster.py y selección automática
  models.py      Segment, Transcript y formatos
  clips.py       cut(), parse_time()
  _fs.py         escritura en carpeta privada + publicación atómica
  cli.py         CLI (transcribir y `cortar`)
docs/superpowers/specs/   diseños · docs/superpowers/plans/   planes de implementación
```

En macOS con el Escritorio en iCloud, el entorno vive fuera de la sincronización:
`.venv` es un enlace a `.venv.nosync` (y `.git` un fichero que apunta a `.git.nosync`).
Si iCloud sincroniza el venv, marca sus `.pth` como ocultos, Python ≥ 3.12.13 los ignora
y aparece `ModuleNotFoundError: No module named 'transcriba'`. Para recrearlo:
```bash
rm -rf .venv .venv.nosync && mkdir .venv.nosync && ln -s .venv.nosync .venv && uv sync --all-extras
```
