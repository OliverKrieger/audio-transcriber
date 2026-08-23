# src/diarize/diarize.py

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


def diarize_file(
    src: Path,
    min_speakers: int | None = None,
    max_speakers: int | None = None,
) -> list[SpeakerTurn]:
    token = os.environ.get("HF_TOKEN")

    if not token:
        raise RuntimeError(
            "HF_TOKEN is required for speaker diarization."
        )

    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-community-1",
        token=token,
    )

    kwargs = {}

    if min_speakers is not None:
        kwargs["min_speakers"] = min_speakers

    if max_speakers is not None:
        kwargs["max_speakers"] = max_speakers

    result = pipeline(str(src), **kwargs)

    diarization = result.exclusive_speaker_diarization

    turns = []

    for turn, speaker in diarization:
        turns.append(
            SpeakerTurn(
                start=turn.start,
                end=turn.end,
                speaker=speaker,
            )
        )

    return turns