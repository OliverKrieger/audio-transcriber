# main.py
from __future__ import annotations

import argparse
from pathlib import Path

from converter.converter import convert_folder
from transcribe.transcribe import transcribe_folder


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Batch convert (optional) then transcribe OBS/Discord recordings using faster-whisper."
    )

    p.add_argument(
        "--convert",
        action="store_true",
        help="Run conversion first: data/input -> data/converted, then transcribe data/converted.",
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
        "--initial-prompt",
        default=(
            "This is a tabletop roleplaying game session. "
            "It contains fantasy names, locations, titles, and in-character dialogue. "
            "Do not modernise or correct names."
        ),
        help="Initial prompt to help with context/names.",
    )

    return p


def main() -> None:
    args = build_parser().parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.convert:
        args.converted_dir.mkdir(parents=True, exist_ok=True)
        converted_files = convert_folder(
            input_dir=args.input_dir,
            output_dir=args.converted_dir,
            out_format=args.format,
            bitrate=args.bitrate,
            sample_rate=args.sample_rate,
            mono=args.mono,
            overwrite=args.overwrite,
        )
        source_dir = args.converted_dir
        if not converted_files:
            print("No files converted (maybe input folder is empty). Nothing to transcribe.")
            return
    else:
        # If not converting, prefer converted_dir if it has files, else input_dir.
        source_dir = args.converted_dir if args.converted_dir.exists() and any(args.converted_dir.iterdir()) else args.input_dir

    transcribe_folder(
        input_dir=source_dir,
        output_dir=args.output_dir,
        model_name=args.model,
        device=args.device,
        compute_type=args.compute_type,
        beam_size=args.beam_size,
        vad_filter=not args.no_vad,
        initial_prompt=args.initial_prompt,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
