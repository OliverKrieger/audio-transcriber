from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from pyannote.audio import Pipeline


@dataclass(frozen=True)
class SpeakerTurn:
    start: float
    end: float
    speaker: str


def _load_root_env() -> None:
    """Load simple KEY=VALUE pairs from .env without another dependency."""
    env_path = Path.cwd() / ".env"
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


def diarize_file(
    src: Path,
    *,
    device: str = "cpu",
    num_speakers: int | None = None,
    min_speakers: int | None = None,
    max_speakers: int | None = None,
) -> list[SpeakerTurn]:
    """Run pyannote Community-1 speaker diarization for one audio file."""
    _load_root_env()
    token = os.environ.get("HF_TOKEN")

    if not token:
        raise RuntimeError(
            "HF_TOKEN is required for speaker diarization. "
            "Add HF_TOKEN=hf_... to a .env file in the project root."
        )

    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-community-1",
        token=token,
    )

    if pipeline is None:
        raise RuntimeError(
            "Could not load pyannote/speaker-diarization-community-1. "
            "Make sure you accepted the model conditions on Hugging Face and that HF_TOKEN is valid."
        )

    if device == "cuda":
        import torch

        pipeline.to(torch.device("cuda"))

    kwargs: dict[str, int] = {}
    if num_speakers is not None:
        kwargs["num_speakers"] = num_speakers
    else:
        if min_speakers is not None:
            kwargs["min_speakers"] = min_speakers
        if max_speakers is not None:
            kwargs["max_speakers"] = max_speakers

    result = pipeline(str(src), **kwargs)
    diarization = result.exclusive_speaker_diarization

    return [
        SpeakerTurn(start=turn.start, end=turn.end, speaker=speaker)
        for turn, speaker in diarization
    ]
