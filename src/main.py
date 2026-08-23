# main.py
from __future__ import annotations

import argparse
from pathlib import Path

from converter.converter import convert_folder
from pipeline.runner import process_folder


def load_glossary_prompt(glossary_file: Path | None) -> str:
    if glossary_file is None or not glossary_file.exists():
        return ""

    terms = [
        line.strip()
        for line in glossary_file.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not terms:
        return ""

    return (
        "Campaign glossary. Prefer these exact names, spellings, and terms when heard: "
        + "; ".join(terms)
        + "."
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Batch convert (optional) then transcribe OBS/Discord recordings using faster-whisper."
    )

    p.add_argument(
        "--mode",
        choices=["convert", "transcribe", "convert-transcribe"],
        default="transcribe",
        help="Work mode: convert only, transcribe only, or convert then transcribe (default: transcribe).",
    )
    p.add_argument(
        "--convert",
        dest="mode",
        const="convert-transcribe",
        action="store_const",
        help="Legacy alias for --mode convert-transcribe.",
    )
    p.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data/input"),
        help="Folder containing input media files (default: data/input).",
    )
    p.add_argument(
        "--converted-dir",
        type=Path,
        default=Path("data/converted"),
        help="Folder for converted audio outputs (default: data/converted).",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output"),
        help="Folder for transcript outputs (default: output).",
    )

    # Conversion options
    p.add_argument(
        "--format",
        choices=["mp3", "wav", "flac", "m4a", "opus", "ogg"],
        default="mp3",
        help="Conversion output format (default: mp3).",
    )
    p.add_argument(
        "--bitrate",
        default="160k",
        help="Audio bitrate for lossy formats (e.g. 128k, 160k, 192k). Ignored for wav. (default: 160k)",
    )
    p.add_argument(
        "--sample-rate",
        type=int,
        default=None,
        help="Resample to this rate (e.g. 48000). If omitted, keep original.",
    )
    p.add_argument(
        "--mono",
        action="store_true",
        help="Force mono output (can improve transcription for messy stereo mixes).",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing converted files / transcripts.",
    )

    # Transcription options
    p.add_argument(
        "--model",
        default="large-v3",
        help="Whisper model name (default: large-v3). Common: medium, large-v3",
    )
    p.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu",
        help="Device for inference (default: cpu). Use cuda if you have an NVIDIA GPU + torch CUDA.",
    )
    p.add_argument(
        "--compute-type",
        default="int8",
        help="Compute type (default: int8). For cuda, float16 is common.",
    )
    p.add_argument(
        "--beam-size",
        type=int,
        default=5,
        help="Beam size (default: 5).",
    )
    p.add_argument(
        "--no-vad",
        action="store_true",
        help="Disable VAD filter (default is enabled).",
    )
    p.add_argument(
        "--no-timestamps",
        action="store_true",
        help="Write plain transcript lines without timestamps (timestamps are enabled by default).",
    )
    p.add_argument(
        "--glossary-file",
        type=Path,
        default=Path("glossary.txt"),
        help="Optional campaign glossary file to add to the Whisper prompt (default: glossary.txt).",
    )
    p.add_argument(
        "--initial-prompt",
        default=(
            "This is a tabletop roleplaying game session. "
            "It contains fantasy names, locations, titles, and in-character dialogue. "
            "Do not modernise or correct names."
        ),
        help="Initial prompt to help with context/names.",
    )

    # Speaker diarization options
    p.add_argument(
        "--diarize",
        action="store_true",
        help="Detect speakers with pyannote and reconstruct conversational turns.",
    )
    p.add_argument(
        "--num-speakers",
        type=int,
        default=None,
        help="Exact number of speakers, if known.",
    )
    p.add_argument(
        "--min-speakers",
        type=int,
        default=None,
        help="Minimum expected number of speakers.",
    )
    p.add_argument(
        "--max-speakers",
        type=int,
        default=None,
        help="Maximum expected number of speakers.",
    )
    p.add_argument(
        "--max-utterance-gap",
        type=float,
        default=1.5,
        help="Maximum silence in seconds for merging adjacent words from the same speaker (default: 1.5).",
    )

    return p


def main() -> None:
    args = build_parser().parse_args()

    if args.num_speakers is not None and (args.min_speakers is not None or args.max_speakers is not None):
        raise SystemExit("Use either --num-speakers or --min-speakers/--max-speakers, not both.")
    if args.min_speakers is not None and args.max_speakers is not None and args.min_speakers > args.max_speakers:
        raise SystemExit("--min-speakers cannot be greater than --max-speakers.")
    if args.max_utterance_gap < 0:
        raise SystemExit("--max-utterance-gap must be zero or greater.")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.mode in {"convert", "convert-transcribe"}:
        args.converted_dir.mkdir(parents=True, exist_ok=True)
        convert_folder(
            input_dir=args.input_dir,
            output_dir=args.converted_dir,
            out_format=args.format,
            bitrate=args.bitrate,
            sample_rate=args.sample_rate,
            mono=args.mono,
            overwrite=args.overwrite,
        )

    if args.mode == "convert":
        return

    if args.mode == "convert-transcribe":
        source_dir = args.converted_dir
        if not args.converted_dir.exists() or not any(args.converted_dir.iterdir()):
            print("No converted files found after conversion. Nothing to transcribe.")
            return
    else:
        # If not converting, prefer converted_dir if it has files, else input_dir.
        source_dir = args.converted_dir if args.converted_dir.exists() and any(args.converted_dir.iterdir()) else args.input_dir

    glossary_prompt = load_glossary_prompt(args.glossary_file)
    initial_prompt = " ".join(part for part in [args.initial_prompt, glossary_prompt] if part)

    process_folder(
        input_dir=source_dir,
        output_dir=args.output_dir,
        model_name=args.model,
        device=args.device,
        compute_type=args.compute_type,
        beam_size=args.beam_size,
        vad_filter=not args.no_vad,
        initial_prompt=initial_prompt,
        timestamps=not args.no_timestamps,
        overwrite=args.overwrite,
        diarize=args.diarize,
        num_speakers=args.num_speakers,
        min_speakers=args.min_speakers,
        max_speakers=args.max_speakers,
        max_utterance_gap=args.max_utterance_gap,
    )


if __name__ == "__main__":
    main()
