# converter.py
from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List


@dataclass(frozen=True)
class ConvertConfig:
    out_format: str = "mp3"     # mp3, wav, flac, m4a, opus, ogg
    bitrate: str = "160k"       # used for lossy (mp3/opus/ogg/m4a), ignored for wav
    sample_rate: int | None = None
    mono: bool = False
    overwrite: bool = False


SUPPORTED_INPUT_EXTS = {
    ".mkv", ".mp4", ".mov", ".avi",
    ".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".webm",
}


def _build_ffmpeg_cmd(src: Path, dst: Path, cfg: ConvertConfig) -> list[str]:
    # -vn = drop video if present
    cmd: list[str] = ["ffmpeg"]

    if cfg.overwrite:
        cmd.append("-y")
    else:
        cmd.append("-n")

    cmd += ["-i", str(src), "-vn"]

    # Channels
    if cfg.mono:
        cmd += ["-ac", "1"]

    # Resample
    if cfg.sample_rate:
        cmd += ["-ar", str(cfg.sample_rate)]

    fmt = cfg.out_format.lower()

    # Codec/bitrate choices
    if fmt == "wav":
        # PCM WAV; no bitrate flag.
        cmd += ["-c:a", "pcm_s16le"]
    elif fmt == "mp3":
        cmd += ["-c:a", "libmp3lame", "-b:a", cfg.bitrate]
    elif fmt == "flac":
        cmd += ["-c:a", "flac"]
    elif fmt == "m4a":
        # AAC in an M4A container
        cmd += ["-c:a", "aac", "-b:a", cfg.bitrate]
    elif fmt == "opus":
        # Opus in an Ogg container is typical, but .opus container is also fine
        cmd += ["-c:a", "libopus", "-b:a", cfg.bitrate]
    elif fmt == "ogg":
        # Vorbis
        cmd += ["-c:a", "libvorbis", "-b:a", cfg.bitrate]
    else:
        raise ValueError(f"Unsupported output format: {fmt}")

    cmd.append(str(dst))
    return cmd


def convert_file(src: Path, dst: Path, cfg: ConvertConfig) -> bool:
    """
    Convert a single file via ffmpeg. Returns True if conversion was performed, False if skipped.
    """
    if not src.exists():
        raise FileNotFoundError(src)

    if dst.exists() and not cfg.overwrite:
        return False

    dst.parent.mkdir(parents=True, exist_ok=True)

    cmd = _build_ffmpeg_cmd(src, dst, cfg)
    # Capture stderr so errors show nicely without flooding normal output unless needed
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed for {src.name}\n\nCommand:\n  {' '.join(cmd)}\n\nError:\n{proc.stderr}"
        )
    return True


def convert_folder(
    input_dir: Path,
    output_dir: Path,
    out_format: str = "mp3",
    bitrate: str = "160k",
    sample_rate: int | None = None,
    mono: bool = False,
    overwrite: bool = False,
) -> List[Path]:
    """
    Convert all supported files in input_dir into output_dir with the chosen format.
    Returns list of output files that exist after conversion.
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    if not input_dir.exists():
        raise FileNotFoundError(f"Input dir does not exist: {input_dir}")

    cfg = ConvertConfig(
        out_format=out_format,
        bitrate=bitrate,
        sample_rate=sample_rate,
        mono=mono,
        overwrite=overwrite,
    )

    converted: List[Path] = []
    files = [p for p in sorted(input_dir.iterdir()) if p.is_file() and p.suffix.lower() in SUPPORTED_INPUT_EXTS]

    if not files:
        print(f"No supported input files found in {input_dir}")
        return converted

    print(f"Converting {len(files)} file(s) from {input_dir} -> {output_dir} as .{out_format}")

    for src in files:
        dst = output_dir / f"{src.stem}.{out_format}"
        did = convert_file(src, dst, cfg)
        if did:
            print(f"  ✔ {src.name} -> {dst.name}")
        else:
            print(f"  ↷ Skipped (exists): {dst.name}")
        converted.append(dst)

    return converted
