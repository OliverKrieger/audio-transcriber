from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

from gpu.thermal import GpuThermalConfig, GpuThermalController
from diarize.diarize import SpeakerTurn, diarize_file_chunked
from transcribe.transcribe import (
    SUPPORTED_TRANSCRIBE_EXTS,
    TranscribeConfig,
    TranscribedWord,
    format_timestamp,
    transcribe_file,
)


@dataclass(frozen=True)
class DiarizeConfig:
    enabled: bool = False
    device: str = "cpu"
    num_speakers: int | None = None
    min_speakers: int | None = None
    max_speakers: int | None = None
    max_utterance_gap: float = 1.5
    timestamps: bool = True
    overwrite: bool = False
    chunk_seconds: float = 900.0
    overlap_seconds: float = 30.0
    speaker_match_threshold: float = 0.50
    gpu_thermal_guard: bool = True
    gpu_device_index: int = 0
    gpu_pause_temp_c: int = 84
    gpu_resume_temp_c: int = 75
    gpu_thermal_poll_seconds: float = 1.0
    cleanup_chunk_cache: bool = True


@dataclass
class Utterance:
    start: float
    end: float
    speaker: str
    text: str


def _join_word_text(existing: str, new_word: str) -> str:
    if not existing:
        return new_word.strip()
    if new_word.startswith(" "):
        return existing + new_word

    stripped = new_word.strip()
    if not stripped:
        return existing
    if stripped[0] in set(".,!?;:%)]}\"'"):
        return existing + stripped
    return existing + " " + stripped


def _speaker_for_word(word: TranscribedWord, turns: list[SpeakerTurn]) -> str | None:
    best_speaker: str | None = None
    best_overlap = 0.0

    for turn in turns:
        overlap = max(0.0, min(word.end, turn.end) - max(word.start, turn.start))
        if overlap > best_overlap:
            best_overlap = overlap
            best_speaker = turn.speaker

    if best_speaker is not None:
        return best_speaker

    midpoint = (word.start + word.end) / 2.0
    closest_turn: SpeakerTurn | None = None
    closest_distance = float("inf")

    for turn in turns:
        if midpoint < turn.start:
            distance = turn.start - midpoint
        elif midpoint > turn.end:
            distance = midpoint - turn.end
        else:
            distance = 0.0

        if distance < closest_distance:
            closest_distance = distance
            closest_turn = turn

    if closest_turn is not None and closest_distance <= 1.0:
        return closest_turn.speaker
    return None


def _friendly_speaker_labels(turns: list[SpeakerTurn]) -> dict[str, str]:
    labels: dict[str, str] = {}
    for turn in turns:
        if turn.speaker not in labels:
            labels[turn.speaker] = f"Speaker {len(labels) + 1}"
    return labels


def build_utterances(
    words: list[TranscribedWord],
    turns: list[SpeakerTurn],
    *,
    max_gap: float = 1.5,
) -> list[Utterance]:
    if not words:
        return []

    friendly = _friendly_speaker_labels(turns)
    utterances: list[Utterance] = []
    current: Utterance | None = None

    for word in words:
        raw_speaker = _speaker_for_word(word, turns)
        speaker = friendly.get(raw_speaker, "Unknown Speaker") if raw_speaker else "Unknown Speaker"

        if current is None:
            current = Utterance(word.start, word.end, speaker, word.text.strip())
            continue

        gap = max(0.0, word.start - current.end)
        if speaker == current.speaker and gap <= max_gap:
            current.text = _join_word_text(current.text, word.text)
            current.end = word.end
        else:
            current.text = current.text.strip()
            utterances.append(current)
            current = Utterance(word.start, word.end, speaker, word.text.strip())

    if current is not None:
        current.text = current.text.strip()
        utterances.append(current)

    return utterances


def _write_diarized_transcript(
    out_txt: Path,
    utterances: list[Utterance],
    *,
    timestamps: bool,
) -> None:
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_txt.with_suffix(out_txt.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        for utterance in utterances:
            if timestamps:
                start = format_timestamp(utterance.start)
                end = format_timestamp(utterance.end)
                f.write(f"[{start} -> {end}] {utterance.speaker}: {utterance.text}\n")
            else:
                f.write(f"{utterance.speaker}: {utterance.text}\n")
    tmp_path.replace(out_txt)


def run_diarization_stage(
    src: Path,
    words: list[TranscribedWord],
    diarized_txt: Path,
    cfg: DiarizeConfig,
) -> bool:
    if not cfg.enabled:
        return False

    if diarized_txt.exists() and not cfg.overwrite:
        print(f"  ↷ Diarisation skipped (exists): {diarized_txt.name}")
        return True

    print("  Diarizing speakers...")
    cache_dir = diarized_txt.parent / ".diarization_cache" / src.stem
    try:
        from transcribe.transcribe import get_duration_seconds

        thermal_controller: GpuThermalController | None = None
        if cfg.device == "cuda" and cfg.gpu_thermal_guard:
            thermal_controller = GpuThermalController(
                GpuThermalConfig(
                    enabled=True,
                    device_index=cfg.gpu_device_index,
                    pause_temp_c=cfg.gpu_pause_temp_c,
                    resume_temp_c=cfg.gpu_resume_temp_c,
                    poll_seconds=cfg.gpu_thermal_poll_seconds,
                )
            )

        if thermal_controller is not None:
            thermal_controller.start()
        try:
            turns = diarize_file_chunked(
                src,
                cache_dir,
                duration=get_duration_seconds(src),
                device=cfg.device,
                num_speakers=cfg.num_speakers,
                min_speakers=cfg.min_speakers,
                max_speakers=cfg.max_speakers,
                chunk_seconds=cfg.chunk_seconds,
                overlap_seconds=cfg.overlap_seconds,
                speaker_match_threshold=cfg.speaker_match_threshold,
                thermal_controller=thermal_controller,
                overwrite=cfg.overwrite,
            )
        finally:
            if thermal_controller is not None:
                thermal_controller.close()
        utterances = build_utterances(words, turns, max_gap=cfg.max_utterance_gap)
        _write_diarized_transcript(diarized_txt, utterances, timestamps=cfg.timestamps)
    except Exception as exc:
        print(f"  ✖ Diarisation failed: {exc}")
        print("  ↳ Whisper transcription/checkpoint has been preserved; rerun after fixing diarisation.")
        return False

    speakers = {u.speaker for u in utterances if u.speaker != "Unknown Speaker"}
    if cfg.cleanup_chunk_cache:
        import shutil
        shutil.rmtree(cache_dir, ignore_errors=True)
        print("  ✔ Diarization chunk checkpoints cleaned up after successful merge")
    print(f"  ✔ Diarized transcript saved: {diarized_txt}")
    print(f"  Speakers detected: {len(speakers)}")
    return True


def process_file(
    src: Path,
    output_dir: Path,
    transcribe_cfg: TranscribeConfig,
    diarize_cfg: DiarizeConfig,
) -> Path:
    """Run only the stages that have not already completed."""
    raw_txt = output_dir / f"{src.stem}.txt"
    words_json = output_dir / f"{src.stem}.words.json"
    diarized_txt = output_dir / f"{src.stem}.diarized.txt"

    words = transcribe_file(src, raw_txt, words_json, transcribe_cfg)

    if diarize_cfg.enabled:
        run_diarization_stage(src, words, diarized_txt, diarize_cfg)
        if diarized_txt.exists():
            return diarized_txt

    return raw_txt


def process_folder(
    input_dir: Path,
    output_dir: Path,
    *,
    model_name: str = "large-v3",
    device: str = "cpu",
    compute_type: str = "int8",
    beam_size: int = 5,
    vad_filter: bool = True,
    initial_prompt: str = TranscribeConfig.initial_prompt,
    timestamps: bool = True,
    overwrite: bool = False,
    diarize: bool = False,
    num_speakers: int | None = None,
    min_speakers: int | None = None,
    max_speakers: int | None = None,
    max_utterance_gap: float = 1.5,
    diarization_chunk_seconds: float = 900.0,
    diarization_overlap_seconds: float = 30.0,
    speaker_match_threshold: float = 0.50,
    gpu_thermal_guard: bool = True,
    gpu_device_index: int = 0,
    gpu_pause_temp_c: int = 84,
    gpu_resume_temp_c: int = 75,
    gpu_thermal_poll_seconds: float = 1.0,
    keep_diarization_cache: bool = False,
) -> List[Path]:
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    if not input_dir.exists():
        raise FileNotFoundError(f"Input dir does not exist: {input_dir}")

    transcribe_cfg = TranscribeConfig(
        model_name=model_name,
        device=device,
        compute_type=compute_type,
        beam_size=beam_size,
        vad_filter=vad_filter,
        initial_prompt=initial_prompt,
        timestamps=timestamps,
        overwrite=overwrite,
    )
    diarize_cfg = DiarizeConfig(
        enabled=diarize,
        device=device,
        num_speakers=num_speakers,
        min_speakers=min_speakers,
        max_speakers=max_speakers,
        max_utterance_gap=max_utterance_gap,
        timestamps=timestamps,
        overwrite=overwrite,
        chunk_seconds=diarization_chunk_seconds,
        overlap_seconds=diarization_overlap_seconds,
        speaker_match_threshold=speaker_match_threshold,
        gpu_thermal_guard=gpu_thermal_guard,
        gpu_device_index=gpu_device_index,
        gpu_pause_temp_c=gpu_pause_temp_c,
        gpu_resume_temp_c=gpu_resume_temp_c,
        gpu_thermal_poll_seconds=gpu_thermal_poll_seconds,
        cleanup_chunk_cache=not keep_diarization_cache,
    )

    files = [
        p for p in sorted(input_dir.iterdir())
        if p.is_file() and p.suffix.lower() in SUPPORTED_TRANSCRIBE_EXTS
    ]
    if not files:
        print(f"No transcribable files found in {input_dir}")
        return []

    print(f"Processing {len(files)} file(s) from {input_dir} -> {output_dir}")
    outputs: List[Path] = []

    for src in files:
        print(f"- {src.name}")
        outputs.append(process_file(src, output_dir, transcribe_cfg, diarize_cfg))

    return outputs
