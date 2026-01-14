from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import Iterable

from faster_whisper import WhisperModel
from tqdm import tqdm


def get_duration_seconds(path: str | Path) -> float:
    """
    Uses ffprobe (bundled with ffmpeg) to get duration in seconds.
    """
    path = str(path)
    # ffprobe prints duration as a float (in seconds)
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            path,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(result.stdout.strip())


def main() -> None:
    audio_path = Path("data/session_01.wav")
    out_path = Path("session_01.txt")

    total_seconds = get_duration_seconds(audio_path)
    total_seconds_int = max(1, int(math.ceil(total_seconds)))

    model = WhisperModel("large-v3", device="cpu", compute_type="int8")

    segments, info = model.transcribe(
        str(audio_path),
        beam_size=5,
        vad_filter=True,
        condition_on_previous_text=True,
        initial_prompt=(
            "This is a tabletop roleplaying game session. "
            "It contains fantasy names, locations, titles, and in-character dialogue. "
            "Do not modernise or correct names."
        ),
    )

    print(f"Detected language: {info.language}")
    print(f"Audio length: {total_seconds/60:.1f} minutes")

    # Write incrementally + show progress based on segment end timestamp
    last_progress = 0

    with out_path.open("w", encoding="utf-8") as f, tqdm(
        total=total_seconds_int,
        unit="s",
        desc="Transcribing",
        dynamic_ncols=True,
    ) as pbar:
        for seg in segments:
            # Write text as we go
            f.write(seg.text.strip() + "\n")

            # Update progress bar up to this segment's end time
            progress = min(total_seconds_int, int(seg.end))
            delta = max(0, progress - last_progress)
            if delta:
                pbar.update(delta)
                last_progress = progress

        # Ensure bar completes even if last seg ends early
        if last_progress < total_seconds_int:
            pbar.update(total_seconds_int - last_progress)

    print(f"Transcript written to: {out_path.resolve()}")


if __name__ == "__main__":
    main()
