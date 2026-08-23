from __future__ import annotations

import gc
import json
import math
import os
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from pyannote.audio import Pipeline
from pyannote.audio.pipelines.utils.hook import ProgressHook


MODEL_NAME = "pyannote/speaker-diarization-community-1"


@dataclass(frozen=True)
class SpeakerTurn:
    start: float
    end: float
    speaker: str


@dataclass(frozen=True)
class ChunkSpec:
    index: int
    core_start: float
    core_end: float
    process_start: float
    process_end: float


@dataclass
class ChunkResult:
    spec: ChunkSpec
    turns: list[SpeakerTurn]
    speaker_embeddings: dict[str, list[float]]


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


def _atomic_json_write(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        with tmp_path.open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        tmp_path.replace(path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _build_pipeline(device: str) -> Pipeline:
    _load_root_env()
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError(
            "HF_TOKEN is required for speaker diarization. "
            "Add HF_TOKEN=hf_... to a .env file in the project root."
        )

    pipeline = Pipeline.from_pretrained(MODEL_NAME, token=token)
    if pipeline is None:
        raise RuntimeError(
            f"Could not load {MODEL_NAME}. Make sure you accepted the model "
            "conditions on Hugging Face and that HF_TOKEN is valid."
        )

    if device == "cuda":
        import torch

        pipeline.to(torch.device("cuda"))

    return pipeline


def _speaker_kwargs(
    *,
    num_speakers: int | None,
    min_speakers: int | None,
    max_speakers: int | None,
) -> dict[str, int]:
    kwargs: dict[str, int] = {}
    if num_speakers is not None:
        # In chunked mode, --num-speakers describes the whole recording. A single
        # 15-minute chunk may legitimately contain fewer active speakers, so do
        # not force every chunk to invent exactly N clusters. Treat it as a cap.
        kwargs["min_speakers"] = 1
        kwargs["max_speakers"] = num_speakers
    else:
        if min_speakers is not None:
            kwargs["min_speakers"] = min_speakers
        if max_speakers is not None:
            kwargs["max_speakers"] = max_speakers
    return kwargs


def _make_chunk_specs(
    duration: float,
    *,
    chunk_seconds: float,
    overlap_seconds: float,
) -> list[ChunkSpec]:
    if chunk_seconds <= 0:
        raise ValueError("chunk_seconds must be greater than zero")
    if overlap_seconds < 0:
        raise ValueError("overlap_seconds must be zero or greater")

    specs: list[ChunkSpec] = []
    count = max(1, int(math.ceil(duration / chunk_seconds)))
    for index in range(count):
        core_start = index * chunk_seconds
        core_end = min(duration, (index + 1) * chunk_seconds)
        process_start = max(0.0, core_start - overlap_seconds)
        process_end = min(duration, core_end + overlap_seconds)
        specs.append(
            ChunkSpec(
                index=index,
                core_start=core_start,
                core_end=core_end,
                process_start=process_start,
                process_end=process_end,
            )
        )
    return specs


def _extract_chunk(src: Path, dst: Path, spec: ChunkSpec) -> None:
    """Extract a bounded PCM WAV chunk. The file is temporary and always cleaned."""
    duration = spec.process_end - spec.process_start
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{spec.process_start:.3f}",
            "-i",
            str(src),
            "-t",
            f"{duration:.3f}",
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(dst),
        ],
        check=True,
    )


def _run_chunk(
    pipeline: Pipeline,
    chunk_path: Path,
    spec: ChunkSpec,
    *,
    num_speakers: int | None,
    min_speakers: int | None,
    max_speakers: int | None,
) -> ChunkResult:
    kwargs = _speaker_kwargs(
        num_speakers=num_speakers,
        min_speakers=min_speakers,
        max_speakers=max_speakers,
    )

    with ProgressHook() as hook:
        output = pipeline(str(chunk_path), **kwargs, hook=hook)

    diarization = output.exclusive_speaker_diarization
    labels = output.speaker_diarization.labels()
    embeddings = output.speaker_embeddings

    speaker_embeddings: dict[str, list[float]] = {}
    if embeddings is not None:
        for index, label in enumerate(labels):
            if index >= len(embeddings):
                break
            vector = np.asarray(embeddings[index], dtype=np.float32)
            if vector.size == 0 or not np.all(np.isfinite(vector)):
                continue
            norm = float(np.linalg.norm(vector))
            if norm <= 1e-8:
                continue
            speaker_embeddings[label] = vector.tolist()

    turns = [
        SpeakerTurn(
            start=spec.process_start + float(turn.start),
            end=spec.process_start + float(turn.end),
            speaker=speaker,
        )
        for turn, speaker in diarization
    ]
    return ChunkResult(spec=spec, turns=turns, speaker_embeddings=speaker_embeddings)


def _chunk_to_json(result: ChunkResult) -> dict[str, Any]:
    return {
        "spec": asdict(result.spec),
        "turns": [asdict(turn) for turn in result.turns],
        "speaker_embeddings": result.speaker_embeddings,
    }


def _chunk_from_json(path: Path) -> ChunkResult:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return ChunkResult(
        spec=ChunkSpec(**data["spec"]),
        turns=[SpeakerTurn(**turn) for turn in data["turns"]],
        speaker_embeddings={k: list(v) for k, v in data.get("speaker_embeddings", {}).items()},
    )


def _manifest_data(
    src: Path,
    *,
    duration: float,
    chunk_seconds: float,
    overlap_seconds: float,
    num_speakers: int | None,
    min_speakers: int | None,
    max_speakers: int | None,
) -> dict[str, Any]:
    stat = src.stat()
    return {
        "version": 1,
        "model": MODEL_NAME,
        "source": str(src.resolve()),
        "source_size": stat.st_size,
        "source_mtime_ns": stat.st_mtime_ns,
        "duration": duration,
        "chunk_seconds": chunk_seconds,
        "overlap_seconds": overlap_seconds,
        "num_speakers": num_speakers,
        "min_speakers": min_speakers,
        "max_speakers": max_speakers,
    }


def _prepare_cache(cache_dir: Path, manifest: dict[str, Any], overwrite: bool) -> None:
    manifest_path = cache_dir / "manifest.json"
    stale_tmp_dir = cache_dir / ".tmp"

    # A hard process/system crash cannot execute finally. Remove any stale audio
    # scratch space left by such a failure before doing anything else.
    shutil.rmtree(stale_tmp_dir, ignore_errors=True)

    if overwrite:
        shutil.rmtree(cache_dir, ignore_errors=True)

    if manifest_path.exists():
        try:
            with manifest_path.open("r", encoding="utf-8") as f:
                existing = json.load(f)
        except (OSError, json.JSONDecodeError):
            existing = None

        if existing != manifest:
            print("  ↻ Diarization settings/source changed; discarding stale chunk checkpoints.")
            shutil.rmtree(cache_dir, ignore_errors=True)

    cache_dir.mkdir(parents=True, exist_ok=True)
    _atomic_json_write(manifest_path, manifest)


def _cosine_similarity(a: list[float], b: np.ndarray) -> float:
    av = np.asarray(a, dtype=np.float32)
    if av.size == 0 or av.shape != b.shape:
        return -1.0
    denom = float(np.linalg.norm(av) * np.linalg.norm(b))
    if denom <= 1e-8:
        return -1.0
    return float(np.dot(av, b) / denom)


def _reconcile_chunk_speakers(
    chunks: list[ChunkResult],
    *,
    exact_num_speakers: int | None,
    match_threshold: float,
) -> list[SpeakerTurn]:
    """Map chunk-local labels to stable global speakers using speaker centroids."""
    global_centroids: dict[str, np.ndarray] = {}
    global_counts: dict[str, int] = {}
    next_global = 1
    merged_turns: list[SpeakerTurn] = []

    for chunk in chunks:
        local_labels = sorted({turn.speaker for turn in chunk.turns})
        local_vectors = {
            label: np.asarray(chunk.speaker_embeddings[label], dtype=np.float32)
            for label in local_labels
            if label in chunk.speaker_embeddings
        }

        mapping: dict[str, str] = {}

        if not global_centroids:
            for label in local_labels:
                global_label = f"GLOBAL_{next_global:03d}"
                next_global += 1
                mapping[label] = global_label
        else:
            candidates: list[tuple[float, str, str]] = []
            for local_label, local_vec in local_vectors.items():
                for global_label, global_vec in global_centroids.items():
                    score = _cosine_similarity(local_vec.tolist(), global_vec)
                    candidates.append((score, local_label, global_label))

            used_local: set[str] = set()
            used_global: set[str] = set()
            for score, local_label, global_label in sorted(candidates, reverse=True):
                if local_label in used_local or global_label in used_global:
                    continue
                if exact_num_speakers is None and score < match_threshold:
                    continue
                mapping[local_label] = global_label
                used_local.add(local_label)
                used_global.add(global_label)

            # With an exact speaker count, prefer reusing currently unmatched global
            # slots rather than inventing Speaker 6 because one chunk centroid was weak.
            unmatched_globals = [g for g in global_centroids if g not in used_global]
            for local_label in local_labels:
                if local_label in mapping:
                    continue
                if exact_num_speakers is not None and unmatched_globals:
                    mapping[local_label] = unmatched_globals.pop(0)
                elif exact_num_speakers is None or len(global_centroids) < exact_num_speakers:
                    mapping[local_label] = f"GLOBAL_{next_global:03d}"
                    next_global += 1
                else:
                    # We already have the requested global speaker count. Reuse
                    # the closest existing identity rather than creating Speaker N+1.
                    vector = local_vectors.get(local_label)
                    if vector is not None and global_centroids:
                        mapping[local_label] = max(
                            global_centroids,
                            key=lambda global_label: _cosine_similarity(
                                vector.tolist(), global_centroids[global_label]
                            ),
                        )
                    else:
                        mapping[local_label] = next(iter(global_centroids))

        # Update running centroids once labels have global identities.
        for local_label, global_label in mapping.items():
            vector = local_vectors.get(local_label)
            if vector is None or vector.size == 0 or not np.all(np.isfinite(vector)):
                continue
            norm = float(np.linalg.norm(vector))
            if norm <= 1e-8:
                continue
            vector = vector / norm
            if global_label not in global_centroids:
                global_centroids[global_label] = vector
                global_counts[global_label] = 1
            else:
                count = global_counts[global_label]
                centroid = (global_centroids[global_label] * count + vector) / (count + 1)
                centroid_norm = float(np.linalg.norm(centroid))
                if centroid_norm > 1e-8:
                    centroid = centroid / centroid_norm
                global_centroids[global_label] = centroid
                global_counts[global_label] = count + 1

        # Overlap is context only. Keep/clip turns to this chunk's non-overlapping core.
        for turn in chunk.turns:
            start = max(turn.start, chunk.spec.core_start)
            end = min(turn.end, chunk.spec.core_end)
            if end <= start:
                continue
            merged_turns.append(
                SpeakerTurn(start=start, end=end, speaker=mapping[turn.speaker])
            )

    merged_turns.sort(key=lambda turn: (turn.start, turn.end))

    # Collapse directly adjacent same-speaker turns introduced by chunk boundaries.
    collapsed: list[SpeakerTurn] = []
    for turn in merged_turns:
        if (
            collapsed
            and collapsed[-1].speaker == turn.speaker
            and turn.start <= collapsed[-1].end + 0.05
        ):
            previous = collapsed[-1]
            collapsed[-1] = SpeakerTurn(
                start=previous.start,
                end=max(previous.end, turn.end),
                speaker=previous.speaker,
            )
        else:
            collapsed.append(turn)
    return collapsed


def diarize_file_chunked(
    src: Path,
    cache_dir: Path,
    *,
    duration: float,
    device: str = "cpu",
    num_speakers: int | None = None,
    min_speakers: int | None = None,
    max_speakers: int | None = None,
    chunk_seconds: float = 900.0,
    overlap_seconds: float = 30.0,
    speaker_match_threshold: float = 0.50,
    overwrite: bool = False,
) -> list[SpeakerTurn]:
    """Checkpointed, bounded-memory diarization for long recordings."""
    manifest = _manifest_data(
        src,
        duration=duration,
        chunk_seconds=chunk_seconds,
        overlap_seconds=overlap_seconds,
        num_speakers=num_speakers,
        min_speakers=min_speakers,
        max_speakers=max_speakers,
    )
    _prepare_cache(cache_dir, manifest, overwrite)

    specs = _make_chunk_specs(
        duration,
        chunk_seconds=chunk_seconds,
        overlap_seconds=overlap_seconds,
    )
    print(
        f"  Diarization chunks: {len(specs)} × up to {chunk_seconds / 60:.1f} min "
        f"(+ {overlap_seconds:.0f}s context each side)"
    )

    chunk_results: list[ChunkResult] = []
    missing_specs: list[ChunkSpec] = []
    for spec in specs:
        checkpoint = cache_dir / f"chunk_{spec.index:04d}.json"
        if checkpoint.exists() and not overwrite:
            try:
                chunk_results.append(_chunk_from_json(checkpoint))
                print(f"  ↷ Chunk {spec.index + 1}/{len(specs)} skipped (checkpoint exists)")
                continue
            except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
                checkpoint.unlink(missing_ok=True)
        missing_specs.append(spec)

    if missing_specs:
        pipeline = _build_pipeline(device)
        try:
            # Preserve original order while filling missing checkpoints.
            existing_by_index = {result.spec.index: result for result in chunk_results}
            for spec in missing_specs:
                checkpoint = cache_dir / f"chunk_{spec.index:04d}.json"
                tmp_dir = cache_dir / ".tmp"
                chunk_path = tmp_dir / f"chunk_{spec.index:04d}.wav"
                shutil.rmtree(tmp_dir, ignore_errors=True)
                tmp_dir.mkdir(parents=True, exist_ok=True)

                print(
                    f"  Chunk {spec.index + 1}/{len(specs)}: "
                    f"{spec.core_start / 60:.1f}-{spec.core_end / 60:.1f} min"
                )
                try:
                    _extract_chunk(src, chunk_path, spec)
                    result = _run_chunk(
                        pipeline,
                        chunk_path,
                        spec,
                        num_speakers=num_speakers,
                        min_speakers=min_speakers,
                        max_speakers=max_speakers,
                    )
                    _atomic_json_write(checkpoint, _chunk_to_json(result))
                    existing_by_index[spec.index] = result
                    print(f"  ✔ Chunk checkpoint saved: {checkpoint.name}")
                finally:
                    # Normal exceptions clean immediately. On a hard reboot the next
                    # invocation removes this same .tmp directory in _prepare_cache.
                    shutil.rmtree(tmp_dir, ignore_errors=True)
                    gc.collect()
                    if device == "cuda":
                        try:
                            import torch

                            torch.cuda.empty_cache()
                        except Exception:
                            pass

            chunk_results = [existing_by_index[spec.index] for spec in specs]
        finally:
            del pipeline
            gc.collect()
            if device == "cuda":
                try:
                    import torch

                    torch.cuda.empty_cache()
                except Exception:
                    pass
    else:
        chunk_results.sort(key=lambda result: result.spec.index)

    return _reconcile_chunk_speakers(
        chunk_results,
        exact_num_speakers=num_speakers,
        match_threshold=speaker_match_threshold,
    )
