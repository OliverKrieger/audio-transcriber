# converter.py
from __future__ import annotations

import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List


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


def _add_audio_output_options(cmd: list[str], cfg: ConvertConfig) -> None:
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


def _build_ffmpeg_cmd(src: Path, dst: Path, cfg: ConvertConfig) -> list[str]:
    # -vn = drop video if present
    cmd: list[str] = ["ffmpeg"]

    if cfg.overwrite:
        cmd.append("-y")
    else:
        cmd.append("-n")

    cmd += ["-i", str(src), "-vn"]
    _add_audio_output_options(cmd, cfg)
    cmd.append(str(dst))
    return cmd


def _build_ffmpeg_concat_cmd(list_file: Path, dst: Path, cfg: ConvertConfig) -> list[str]:
    cmd: list[str] = ["ffmpeg"]

    if cfg.overwrite:
        cmd.append("-y")
    else:
        cmd.append("-n")

    cmd += ["-f", "concat", "-safe", "0", "-i", str(list_file), "-vn"]
    _add_audio_output_options(cmd, cfg)
    cmd.append(str(dst))
    return cmd


def _write_concat_list(files: list[Path]) -> Path:
    tmp = tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".ffconcat", delete=False)
    with tmp:
        for file in files:
            escaped = str(file.resolve()).replace("'", "'\\''")
            tmp.write(f"file '{escaped}'\n")
    return Path(tmp.name)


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


def convert_stitched_files(files: list[Path], dst: Path, cfg: ConvertConfig) -> bool:
    """
    Concatenate files in the provided order, then convert as one output.
    Returns True if conversion was performed, False if skipped.
    """
    if not files:
        raise ValueError("No files provided for stitched conversion")

    missing = [src for src in files if not src.exists()]
    if missing:
        raise FileNotFoundError(missing[0])

    if dst.exists() and not cfg.overwrite:
        return False

    dst.parent.mkdir(parents=True, exist_ok=True)

    list_file = _write_concat_list(files)
    try:
        cmd = _build_ffmpeg_concat_cmd(list_file, dst, cfg)
        proc = subprocess.run(cmd, capture_output=True, text=True)
    finally:
        list_file.unlink(missing_ok=True)

    if proc.returncode != 0:
        file_names = ", ".join(src.name for src in files)
        raise RuntimeError(
            f"ffmpeg failed while stitching {file_names}\n\nCommand:\n  {' '.join(cmd)}\n\nError:\n{proc.stderr}"
        )
    return True


def _default_stitch_output_stem(prefix: str) -> str:
    return prefix.rstrip(" _-.") or prefix


def convert_folder(
    input_dir: Path,
    output_dir: Path,
    out_format: str = "mp3",
    bitrate: str = "160k",
    sample_rate: int | None = None,
    mono: bool = False,
    overwrite: bool = False,
    stitch_prefix: str | None = None,
    stitch_output_stem: str | None = None,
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

    if stitch_prefix:
        stitched_inputs = [
            p for p in files
            if p.name.startswith(stitch_prefix) or p.stem.startswith(stitch_prefix)
        ]
        files = [p for p in files if p not in stitched_inputs]

        if stitched_inputs:
            stitched_inputs = sorted(stitched_inputs, key=lambda p: (p.stat().st_mtime, p.name))
            dst_stem = stitch_output_stem or _default_stitch_output_stem(stitch_prefix)
            dst = output_dir / f"{dst_stem}.{out_format}"
            print(
                f"Stitching {len(stitched_inputs)} file(s) with prefix {stitch_prefix!r} "
                f"from {input_dir} -> {dst.name}, ordered by modified time"
            )
            did = convert_stitched_files(stitched_inputs, dst, cfg)
            if did:
                ordered_names = " -> ".join(src.name for src in stitched_inputs)
                print(f"  ✔ {ordered_names} -> {dst.name}")
            else:
                print(f"  ↷ Skipped stitched output (exists): {dst.name}")
            converted.append(dst)
        else:
            print(f"No supported input files found with prefix {stitch_prefix!r} in {input_dir}")

    if not files:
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
