# transcriba

Transcripción **local y offline** de videos y audios con Whisper.
Usa MLX en Macs con Apple Silicon y faster-whisper (CPU) en Linux, con la misma interfaz.

## Requisitos
- Python ≥ 3.11
- `ffmpeg` en el PATH (`brew install ffmpeg` / `apt install ffmpeg`)

## Instalación en otro proyecto
```bash
# Mac Apple Silicon
pip install "transcriba[mlx] @ git+ssh://git@github.com/SoftbotMX/transcriba.git"
# Linux / VPS
pip install "transcriba[faster] @ git+ssh://git@github.com/SoftbotMX/transcriba.git"
```

## Uso como librería
```python
from transcriba import transcribe, TranscribaError

t = transcribe("entrevista.mp4")                 # español, large-v3-turbo, motor automático
t = transcribe("clip.mov", language=None)        # autodetecta idioma
t = transcribe("x.mp4", model="small", cache_dir="/data/modelos")

print(t.text, t.language, t.duration)
for s in t.segments:
    print(s.start, s.end, s.text)
open("x.srt", "w").write(t.to_srt())             # también to_txt / to_vtt / to_json
```
Toda falla esperable lanza `TranscribaError` con un mensaje que explica qué hacer.

## Uso como CLI
```bash
transcriba video.mp4                         # deja video.txt y video.srt al lado
transcriba carpeta/ --format srt,vtt,json    # recursivo; salta los ya transcritos
                                             # sin --force nunca sobrescribe una salida existente
transcriba carpeta/ --out salidas/ --force   # re-transcribe en otra carpeta
transcriba x.mp4 --language auto --model large-v3 --backend faster
```

## Cortar clips
```python
from transcriba import cut, parse_time

clip = cut("entrevista.mp4", start=83.0, end=130.0)                 # exacto → entrevista_01m23s-02m10s.mp4
clip = cut("entrevista.mp4", start=83.0, end=130.0, output="clips/cita.mp4", exact=False)
clip = cut(video, start=seg.start, end=seg.end)                     # directo desde un Segment
parse_time("1:23.5")                                                # → 83.5
```
- `exact=True` (default): re-codifica a H.264/AAC en `.mp4`, preciso al cuadro.
- `exact=False`: copia sin re-codificar; inmediato y sin pérdida, pero puede arrancar en el keyframe anterior.
- Nunca sobrescribe la entrada; un clip existente solo con `force=True`. Si el fin pasa la duración, se recorta con un aviso.

```bash
transcriba cortar entrevista.mp4 01:23-02:10 04:05-04:40
transcriba cortar entrevista.mp4 1:23-2:10 --rapido --out clips/ --force
```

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
o a `cache_dir`. Cada motor descarga su propio formato.

## Límites conocidos
- **Memoria:** el audio completo se carga en RAM como float32 (~230 MB por hora) además del modelo.
  En un VPS de 4 GB, más de ~6 horas en un solo archivo puede agotar la memoria; conviene partir el video.
- **Concurrencia:** dos procesos sobre la misma carpeta no se coordinan. No corrompen archivos
  (escritura atómica con temporales únicos), pero transcriben dos veces y gana la última.

## Desarrollo
```bash
uv sync --all-extras
uv run pytest            # suite rápida, sin modelos
uv run pytest -m slow    # integración real con el modelo tiny
```

En macOS con el Escritorio en iCloud, el entorno vive fuera de la sincronización:
`.venv` es un enlace a `.venv.nosync` (y `.git` un fichero que apunta a `.git.nosync`).
Si iCloud sincroniza el venv, marca sus `.pth` como ocultos, Python ≥ 3.12.13 los ignora
y aparece `ModuleNotFoundError: No module named 'transcriba'`. Para recrearlo:
```bash
rm -rf .venv .venv.nosync && mkdir .venv.nosync && ln -s .venv.nosync .venv && uv sync --all-extras
```
