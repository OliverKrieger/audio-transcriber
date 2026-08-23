from __future__ import annotations

import json
import math
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

from faster_whisper import WhisperModel
from tqdm import tqdm


@dataclass(frozen=True)
class TranscribeConfig:
    model_name: str = "large-v3"
    device: str = "cpu"
    compute_type: str = "int8"
    beam_size: int = 5
    vad_filter: bool = True
    initial_prompt: str = (
        "This is a tabletop roleplaying game session. "
        "It contains fantasy names, locations, titles, and in-character dialogue. "
        "Do not modernise or correct names."
    )
    timestamps: bool = True
    overwrite: bool = False


@dataclass(frozen=True)
class TranscribedWord:
    start: float
    end: float
    text: str


SUPPORTED_TRANSCRIBE_EXTS = {
    ".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".opus",
    ".webm", ".mp4", ".mkv", ".mov", ".avi",
}


def format_timestamp(seconds: float) -> str:
    total_seconds = max(0, int(round(seconds)))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def get_duration_seconds(path: Path) -> float:
    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(result.stdout.strip())


def save_words_json(words: list[TranscribedWord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump([asdict(word) for word in words], f, ensure_ascii=False)
    tmp_path.replace(path)


def load_words_json(path: Path) -> list[TranscribedWord]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return [TranscribedWord(**item) for item in data]


def write_raw_transcript(
    raw_segments: list[tuple[float, float, str]],
    out_txt: Path,
    *,
    timestamps: bool,
) -> None:
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_txt.with_suffix(out_txt.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        for start_seconds, end_seconds, text in raw_segments:
            if timestamps:
                start = format_timestamp(start_seconds)
                end = format_timestamp(end_seconds)
                f.write(f"[{start} -> {end}] {text}\n")
            else:
                f.write(text + "\n")
    tmp_path.replace(out_txt)


def transcription_is_complete(raw_txt: Path, words_json: Path) -> bool:
    """Both files are required for a resumable transcription stage."""
    return raw_txt.exists() and words_json.exists()


def transcribe_file(
    src: Path,
    raw_txt: Path,
    words_json: Path,
    cfg: TranscribeConfig,
) -> list[TranscribedWord]:
    """Run Whisper, checkpoint its output, or load an existing checkpoint."""
    if transcription_is_complete(raw_txt, words_json) and not cfg.overwrite:
        print(f"  ↷ Transcription skipped (checkpoint exists): {raw_txt.name}")
        return load_words_json(words_json)

    if raw_txt.exists() and not words_json.exists() and not cfg.overwrite:
        print("  ! Raw transcript exists but word timestamps are missing; retranscribing once for diarisation support.")

    raw_txt.parent.mkdir(parents=True, exist_ok=True)
    words_json.parent.mkdir(parents=True, exist_ok=True)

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

    print(f"  Language: {info.language} | Length: {total_seconds / 60:.1f} min")

    last_progress = 0
    words: list[TranscribedWord] = []
    raw_segments: list[tuple[float, float, str]] = []

    with tqdm(
        total=total_seconds_int,
        unit="s",
        desc=f"  Transcribing {src.name}",
        dynamic_ncols=True,
    ) as pbar:
        for seg in segments:
            raw_segments.append((float(seg.start), float(seg.end), seg.text.strip()))

            if seg.words:
                for word in seg.words:
                    if word.start is None or word.end is None:
                        continue
                    words.append(
                        TranscribedWord(
                            start=float(word.start),
                            end=float(word.end),
                            text=word.word,
                        )
                    )

            progress = min(total_seconds_int, int(seg.end))
            delta = max(0, progress - last_progress)
            if delta:
                pbar.update(delta)
                last_progress = progress

        if last_progress < total_seconds_int:
            pbar.update(total_seconds_int - last_progress)

    # Checkpoint immediately. Anything failing after this point cannot destroy
    # the expensive Whisper work.
    write_raw_transcript(raw_segments, raw_txt, timestamps=cfg.timestamps)
    save_words_json(words, words_json)

    print(f"  ✔ Transcription saved: {raw_txt}")
    print(f"  ✔ Word timestamps saved: {words_json}")
    return words
