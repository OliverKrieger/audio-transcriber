# transcribe.py
from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import List

from faster_whisper import WhisperModel
from tqdm import tqdm


@dataclass(frozen=True)
class TranscribeConfig:
    model_name: str = "large-v3"
    device: str = "cpu"                 # "cpu" or "cuda"
    compute_type: str = "int8"          # cpu: int8/int8_float16; cuda: float16 is common
    beam_size: int = 5
    vad_filter: bool = True
    initial_prompt: str = (
        "This is a tabletop roleplaying game session. "
        "It contains fantasy names, locations, titles, and in-character dialogue. "
        "Do not modernise or correct names."
    )
    timestamps: bool = True
    overwrite: bool = False


SUPPORTED_TRANSCRIBE_EXTS = {
    ".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".webm", ".mp4", ".mkv", ".mov", ".avi"
}


def format_timestamp(seconds: float) -> str:
    total_seconds = max(0, int(round(seconds)))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def get_duration_seconds(path: Path) -> float:
    """
    Uses ffprobe to get duration in seconds. Requires ffprobe in PATH (bundled with ffmpeg).
    """
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(result.stdout.strip())


def transcribe_file(src: Path, out_txt: Path, cfg: TranscribeConfig) -> None:
    if out_txt.exists() and not cfg.overwrite:
        print(f"  ↷ Skipped (exists): {out_txt.name}")
        return

    out_txt.parent.mkdir(parents=True, exist_ok=True)

    total_seconds = get_duration_seconds(src)
    total_seconds_int = max(1, int(math.ceil(total_seconds)))

    model = WhisperModel(cfg.model_name, device=cfg.device, compute_type=cfg.compute_type)

    segments, info = model.transcribe(
        str(src),
        beam_size=cfg.beam_size,
        vad_filter=cfg.vad_filter,
        condition_on_previous_text=True,
        initial_prompt=cfg.initial_prompt,
        word_timestamps=True,
    )

    print(f"  Language: {info.language} | Length: {total_seconds/60:.1f} min")

    last_progress = 0
    with out_txt.open("w", encoding="utf-8") as f, tqdm(
        total=total_seconds_int,
        unit="s",
        desc=f"  Transcribing {src.name}",
        dynamic_ncols=True,
    ) as pbar:
        for seg in segments:
            text = seg.text.strip()
            if cfg.timestamps:
                start = format_timestamp(seg.start)
                end = format_timestamp(seg.end)
                f.write(f"[{start} -> {end}] {text}\n")
            else:
                f.write(text + "\n")

            progress = min(total_seconds_int, int(seg.end))
            delta = max(0, progress - last_progress)
            if delta:
                pbar.update(delta)
                last_progress = progress

        if last_progress < total_seconds_int:
            pbar.update(total_seconds_int - last_progress)

    print(f"  ✔ Wrote: {out_txt}")


def transcribe_folder(
    input_dir: Path,
    output_dir: Path,
    model_name: str = "large-v3",
    device: str = "cpu",
    compute_type: str = "int8",
    beam_size: int = 5,
    vad_filter: bool = True,
    initial_prompt: str = TranscribeConfig.initial_prompt,
    timestamps: bool = True,
    overwrite: bool = False,
) -> List[Path]:
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    if not input_dir.exists():
        raise FileNotFoundError(f"Input dir does not exist: {input_dir}")

    cfg = TranscribeConfig(
        model_name=model_name,
        device=device,
        compute_type=compute_type,
        beam_size=beam_size,
        vad_filter=vad_filter,
        initial_prompt=initial_prompt,
        timestamps=timestamps,
        overwrite=overwrite,
    )

    files = [p for p in sorted(input_dir.iterdir()) if p.is_file() and p.suffix.lower() in SUPPORTED_TRANSCRIBE_EXTS]
    if not files:
        print(f"No transcribable files found in {input_dir}")
        return []

    print(f"Transcribing {len(files)} file(s) from {input_dir} -> {output_dir}")
    outputs: List[Path] = []

    for src in files:
        out_txt = output_dir / f"{src.stem}.txt"
        print(f"- {src.name}")
        transcribe_file(src, out_txt, cfg)
        outputs.append(out_txt)

    return outputs
