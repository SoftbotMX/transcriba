from __future__ import annotations

from pathlib import Path

from ..models import Segment

MLX_REPOS = {
    "tiny": "mlx-community/whisper-tiny-mlx",
    "base": "mlx-community/whisper-base-mlx",
    "small": "mlx-community/whisper-small-mlx",
    "medium": "mlx-community/whisper-medium-mlx",
    "large-v3": "mlx-community/whisper-large-v3-mlx",
    "large-v3-turbo": "mlx-community/whisper-large-v3-turbo",
}


class MlxBackend:
    name = "mlx"

    def transcribe(
        self, wav_path: Path, *, language: str | None, model: str, cache_dir: Path | None
    ) -> tuple[list[Segment], str | None]:
        import mlx_whisper

        repo = MLX_REPOS[model]
        if cache_dir is not None:
            from huggingface_hub import snapshot_download

            repo = snapshot_download(repo, cache_dir=str(cache_dir))
        result = mlx_whisper.transcribe(
            str(wav_path), path_or_hf_repo=repo, language=language, verbose=None
        )
        segments = [
            Segment(float(s["start"]), float(s["end"]), s["text"])
            for s in result.get("segments", [])
        ]
        return segments, result.get("language", language)
