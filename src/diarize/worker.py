from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# When invoked as `python src/diarize/worker.py`, make `src` importable.
SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from diarize.diarize import (  # noqa: E402
    ChunkSpec,
    _atomic_json_write,
    _build_pipeline,
    _chunk_to_json,
    _run_chunk,
)


def _gpu_memory(label: str) -> None:
    try:
        import torch

        if not torch.cuda.is_available():
            return
        free, total = torch.cuda.mem_get_info()
        allocated = torch.cuda.memory_allocated()
        reserved = torch.cuda.memory_reserved()
        print(
            f"    GPU {label}: allocated={allocated / 1024**3:.2f} GiB | "
            f"reserved={reserved / 1024**3:.2f} GiB | "
            f"free={free / 1024**3:.2f}/{total / 1024**3:.2f} GiB",
            flush=True,
        )
    except Exception as exc:
        print(f"    GPU memory status unavailable: {exc}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Isolated worker for one pyannote diarization chunk.")
    p.add_argument("--chunk-path", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], required=True)
    p.add_argument("--spec-json", required=True)
    p.add_argument("--num-speakers", type=int, default=None)
    p.add_argument("--min-speakers", type=int, default=None)
    p.add_argument("--max-speakers", type=int, default=None)
    return p


def main() -> None:
    args = build_parser().parse_args()
    spec = ChunkSpec(**json.loads(args.spec_json))

    _gpu_memory("before model load")
    pipeline = _build_pipeline(args.device)
    _gpu_memory("after model load")

    result = _run_chunk(
        pipeline,
        args.chunk_path,
        spec,
        num_speakers=args.num_speakers,
        min_speakers=args.min_speakers,
        max_speakers=args.max_speakers,
    )

    # The checkpoint contains only plain JSON-compatible CPU values. Write it
    # before process exit; the OS/CUDA driver then tears down the entire worker.
    _atomic_json_write(args.checkpoint, _chunk_to_json(result))
    _gpu_memory("after chunk")
    print(f"    Worker checkpoint complete: {args.checkpoint.name}", flush=True)


if __name__ == "__main__":
    main()
