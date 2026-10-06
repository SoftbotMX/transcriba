# Cortar clips — Diseño

Fecha: 2026-10-06 · Estado: aprobado en conversación, pendiente revisión del spec escrito
Proyecto base: `docs/superpowers/specs/2026-10-06-transcriba-design.md` (sus reglas globales aplican).

## Propósito

Que `transcriba` pueda **cortar segmentos de un video local por tiempos y guardarlos como clips**, invocable desde otras apps (librería) y desde la terminal (CLI).

### Criterios de éxito
1. `cut("v.mp4", start=83.0, end=130.0)` deja un clip que empieza y termina en esos tiempos (±0.1 s en modo exacto) y devuelve su `Path`.
2. Modo rápido (`exact=False`) produce el clip sin re-codificar.
3. `transcriba cortar v.mp4 01:23-02:10 04:05-04:40` deja ambos clips; un rango inválido no detiene los demás.
4. `transcriba v.mp4` sigue transcribiendo exactamente como hoy.

## Fuera de alcance (YAGNI)
Cortar por texto dicho o por número de segmento, listas de cortes desde archivo, subtítulos (sidecar o quemados), unir clips, cambiar resolución/formato más allá de lo descrito.

## Interfaz pública

```python
from transcriba import cut, parse_time

clip: Path = cut(
    path,                 # str | Path — video (o audio) que ffmpeg lea
    start: float,         # segundos, >= 0
    end: float,           # segundos, > start
    output=None,          # str | Path | None — ruta exacta del clip
    exact=True,           # False = copia sin re-codificar
    force=False,          # True = sobrescribe un clip existente
)

parse_time("83") == 83.0
parse_time("1:23.5") == 83.5
parse_time("01:02:03,250") == 3723.25
```

- Parámetros con nombre y numéricos: pensado para apps. Los strings `MM:SS-MM:SS` solo existen en la CLI.
- Un clip por llamada. Para varios, la app itera.
- Los tiempos son compatibles con `Segment.start/end`, para encadenar transcripción → corte.
- `transcriba.__all__` agrega `cut` y `parse_time`.

### parse_time
Acepta `SS`, `MM:SS`, `HH:MM:SS`, cada uno con fracción opcional separada por `.` o `,`. Minutos y segundos de los campos no iniciales deben ser < 60. Cualquier otra forma (vacío, negativos, letras, `1:2:3:4`, `1:75`) → `InvalidTimeError` con el texto recibido.

## Comportamiento de `cut`

1. Valida `path` (existe → si no `InputNotFoundError`) y ffmpeg/ffprobe en PATH (`FFmpegNotFoundError`).
2. Valida rango: `start >= 0`, `end > start`; si no → `InvalidRangeError`.
3. Lee la duración con `ffprobe`. `start >= duración` → `InvalidRangeError`. `end > duración` → se recorta a la duración y se emite `warnings.warn` (no es error).
4. Salida:
   - `output` dado → esa ruta exacta (la carpeta se crea si no existe).
   - `output=None` → junto al video: `<stem>_<inicio>-<fin><ext>`, tiempos como `01m23s` (o `1h02m03s` si ≥ 1 h; fracción como `01m23.5s` si la hay). `ext` = `.mp4` en modo exacto; la del original en modo rápido.
   - Si la salida ya existe (archivo) y `force=False` → `ClipExistsError`.
   - Si la salida es el propio archivo de entrada (misma ruta física) → `ClipExistsError` siempre, aun con `force`: nunca se sobrescribe la entrada.
5. ffmpeg escribe a un temporal único (`mkstemp` en la carpeta destino, misma extensión) y se renombra con `os.replace` al terminar bien. Si falla, se borra el temporal y se lanza `ClipError` con el final de stderr.

### Comandos ffmpeg
- Exacto: `ffmpeg -nostdin -y -ss <start> -i <in> -t <dur> -map 0:v:0? -map 0:a:0? -c:v libx264 -preset veryfast -crf 18 -pix_fmt yuv420p -c:a aac -b:a 192k -movflags +faststart <tmp.mp4>`
  - `-ss` antes de `-i` con re-codificación es preciso al cuadro en ffmpeg moderno.
  - Si el build de ffmpeg no tiene `libx264` → `ClipError` que sugiere `exact=False` / `--rapido`.
- Rápido: `ffmpeg -nostdin -y -ss <start> -i <in> -t <dur> -map 0 -c copy -avoid_negative_ts make_zero <tmp.ext>`.

### Errores nuevos (en `errors.py`, todos heredan de `TranscribaError`)
`InvalidTimeError`, `InvalidRangeError`, `ClipExistsError`, `ClipError`.

## CLI

```
transcriba cortar VIDEO RANGO... [--rapido] [--out DIR] [--force]
```
- `RANGO` = `INICIO-FIN` con `parse_time` en cada lado (`01:23-02:10`, `83-130`, `1:02:03.5-1:02:30`).
- `--out DIR` → cada clip con su nombre por defecto dentro de `DIR` (la ruta exacta es solo de la librería).
- Cada rango se procesa aparte; un error se imprime y se sigue. Exit 0 si todos salieron, 1 si alguno falló. Un `RANGO` mal escrito es error de uso (exit 2) antes de cortar nada.
- Dispatch: si el primer argumento es `cortar`, se usa el subparser de clips; si no, el comportamiento actual de transcripción sin cambios.
- Ctrl-C → exit 130, como la transcripción.

## Arquitectura
- `src/transcriba/clips.py` — `parse_time`, `cut`, helpers de nombre y de ffprobe. No importa nada de backends.
- `src/transcriba/cli.py` — dispatch `cortar` + función `_main_cortar`.
- `src/transcriba/__init__.py` — exporta `cut`, `parse_time`.

## Pruebas
- `parse_time`: formatos válidos e inválidos (tabla).
- `cut` con video sintético de 4 s (fixture `make_media`): duración del clip exacto ≈ pedida (±0.1 s, vía ffprobe); clip rápido existe y dura ≤ pedida + 2 s; nombre por defecto; `output` explícito con carpeta nueva; rango inválido; `start` fuera del video; `end` recortado con warning; existente sin/con `force`; salida == entrada rechazada aun con `force`; sin temporales sobrantes tras un fallo.
- CLI: varios rangos, uno inválido sigue con el resto (exit 1), rango mal escrito → exit 2, `--out`, y `transcriba <video>` sin cambios (los tests existentes lo cubren).
