#!/usr/bin/env bash
set -euo pipefail

# Linux runner for the Audio Transcriber project.
#
# Common usage:
#   ./run.sh --convert
#   ./run.sh --transcribe
#   ./run.sh --convert-transcribe
#
# Quality-focused D&D session default:
#   ./run.sh --convert-transcribe --format flac --mono --sample-rate 16000
#
# Force CPU:
#   ./run.sh --convert-transcribe --device cpu --compute-type int8
#
# Force NVIDIA GPU:
#   ./run.sh --convert-transcribe --device cuda --compute-type float16
#
# Glossary:
#   Add campaign names and terms to glossary.txt, one per line.

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$project_root"

mode="transcribe"
format="mp3"
bitrate="160k"
sample_rate=""
mono="false"
overwrite="false"
stitch_prefix=""
stitch_output_stem=""
model="large-v3"
device="auto"
compute_type="auto"
beam_size="5"
vad="true"
timestamps="true"
glossary_file="glossary.txt"
diarize="false"
num_speakers=""
min_speakers=""
max_speakers=""
max_utterance_gap="1.5"
diarization_chunk_seconds="900"
diarization_overlap_seconds="30"
speaker_match_threshold="0.50"
gpu_thermal_guard="true"
gpu_device_index="0"
gpu_pause_temp="84"
gpu_resume_temp="75"
gpu_thermal_poll_seconds="1"
keep_diarization_cache="false"

usage() {
    cat <<'USAGE'
Linux runner for the Audio Transcriber project.

Common usage:
  ./run.sh --convert
  ./run.sh --transcribe
  ./run.sh --convert-transcribe

Quality-focused D&D session default:
  ./run.sh --convert-transcribe --format flac --mono --sample-rate 16000

Force CPU:
  ./run.sh --convert-transcribe --device cpu --compute-type int8

Force NVIDIA GPU:
  ./run.sh --convert-transcribe --device cuda --compute-type float16

Glossary:
  Add campaign names and terms to glossary.txt, one per line.

Flags:
  --convert                 Convert data/input -> data/converted only.
  --transcribe              Transcribe existing data/converted, or data/input if no converted files exist.
  --convert-transcribe      Convert first, then transcribe data/converted.
  --format FORMAT           mp3, wav, flac, m4a, opus, ogg. Default: mp3.
  --bitrate RATE            Bitrate for lossy formats. Default: 160k.
  --sample-rate RATE        Resample audio.
  --no-sample-rate          Keep original sample rate. Default.
  --mono / --no-mono        Force mono output. Default: --no-mono.
  --stitch-prefix PREFIX    Convert matching files into one output ordered by modified time.
  --stitch-output-stem STEM Output filename without extension for --stitch-prefix.
  --model MODEL             Whisper model. Default: large-v3.
  --device DEVICE           auto, cpu, cuda. Default: auto.
  --compute-type TYPE       auto, int8, float16, int8_float16, etc. Default: auto.
  --beam-size N             Beam size. Default: 5.
  --no-vad                  Disable voice activity detection.
  --no-timestamps           Write transcript lines without [HH:MM:SS -> HH:MM:SS].
  --glossary-file PATH      Campaign glossary file. Default: glossary.txt.
  --diarize                 Detect speakers and merge words into conversational turns.
  --num-speakers N          Exact number of speakers, if known.
  --min-speakers N          Minimum expected number of speakers.
  --max-speakers N          Maximum expected number of speakers.
  --max-utterance-gap SEC   Max same-speaker silence to merge. Default: 1.5.
  --diarization-chunk-seconds SEC   Core diarization chunk size. Default: 900 (15 min).
  --diarization-overlap-seconds SEC Extra context on each side of a chunk. Default: 30.
  --speaker-match-threshold N       Cross-chunk cosine match threshold. Default: 0.50.
  --no-gpu-thermal-guard             Disable GPU thermal protection for CUDA diarization.
  --gpu-device-index N               NVIDIA GPU index to monitor. Default: 0.
  --gpu-pause-temp C                 Pause diarization at this GPU temperature. Default: 84.
  --gpu-resume-temp C                Resume once cooled to this temperature. Default: 75.
  --gpu-thermal-poll-seconds SEC     Temperature polling interval. Default: 1.
  --keep-diarization-cache          Keep chunk checkpoints after a successful merge.
  --overwrite               Overwrite converted files and transcripts.
  -h, --help                Show this help.
USAGE
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --convert)
            mode="convert"
            shift
            ;;
        --transcribe)
            mode="transcribe"
            shift
            ;;
        --convert-transcribe)
            mode="convert-transcribe"
            shift
            ;;
        --format)
            format="$2"
            shift 2
            ;;
        --bitrate)
            bitrate="$2"
            shift 2
            ;;
        --sample-rate)
            sample_rate="$2"
            shift 2
            ;;
        --no-sample-rate)
            sample_rate=""
            shift
            ;;
        --mono)
            mono="true"
            shift
            ;;
        --no-mono)
            mono="false"
            shift
            ;;
        --model)
            model="$2"
            shift 2
            ;;
        --device)
            device="$2"
            shift 2
            ;;
        --compute-type)
            compute_type="$2"
            shift 2
            ;;
        --beam-size)
            beam_size="$2"
            shift 2
            ;;
        --no-vad)
            vad="false"
            shift
            ;;
        --no-timestamps)
            timestamps="false"
            shift
            ;;
        --glossary-file)
            glossary_file="$2"
            shift 2
            ;;
        --diarize)
            diarize="true"
            shift
            ;;
        --num-speakers)
            num_speakers="$2"
            shift 2
            ;;
        --min-speakers)
            min_speakers="$2"
            shift 2
            ;;
        --max-speakers)
            max_speakers="$2"
            shift 2
            ;;
        --max-utterance-gap)
            max_utterance_gap="$2"
            shift 2
            ;;
        --diarization-chunk-seconds)
            diarization_chunk_seconds="$2"
            shift 2
            ;;
        --diarization-overlap-seconds)
            diarization_overlap_seconds="$2"
            shift 2
            ;;
        --speaker-match-threshold)
            speaker_match_threshold="$2"
            shift 2
            ;;
        --no-gpu-thermal-guard)
            gpu_thermal_guard="false"
            shift
            ;;
        --gpu-device-index)
            gpu_device_index="$2"
            shift 2
            ;;
        --gpu-pause-temp)
            gpu_pause_temp="$2"
            shift 2
            ;;
        --gpu-resume-temp)
            gpu_resume_temp="$2"
            shift 2
            ;;
        --gpu-thermal-poll-seconds)
            gpu_thermal_poll_seconds="$2"
            shift 2
            ;;
        --keep-diarization-cache)
            keep_diarization_cache="true"
            shift
            ;;
        --overwrite)
            overwrite="true"
            shift
            ;;
        --stitch-prefix)
            stitch_prefix="$2"
            shift 2
            ;;
        --stitch-output-stem)
            stitch_output_stem="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage
            exit 2
            ;;
    esac
done

if ! command -v uv >/dev/null 2>&1; then
    echo "uv was not found on PATH. Install it first: https://docs.astral.sh/uv/getting-started/installation/" >&2
    exit 1
fi

if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
    echo "ffmpeg and ffprobe are required. Install ffmpeg with your Linux package manager." >&2
    exit 1
fi

if [[ "$device" == "auto" ]]; then
    if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
        device="cuda"
    else
        device="cpu"
    fi
fi

if [[ "$compute_type" == "auto" ]]; then
    if [[ "$device" == "cuda" ]]; then
        compute_type="float16"
    else
        compute_type="int8"
    fi
fi

mkdir -p data/input data/converted output

if [[ "$device" == "cuda" ]]; then
    echo "Running uv sync --extra gpu..."
    uv sync --extra gpu
else
    echo "Running uv sync..."
    uv sync
fi

if [[ "$device" == "cuda" ]]; then
    cuda_library_path="$(
        uv run python -c 'import importlib.util; cublas = importlib.util.find_spec("nvidia.cublas.lib").submodule_search_locations[0]; cudnn = importlib.util.find_spec("nvidia.cudnn.lib").submodule_search_locations[0]; print(cublas + ":" + cudnn)' 2>/dev/null || true
    )"

    if [[ -z "$cuda_library_path" ]]; then
        cublas_lib="$(find .venv -path '*/nvidia/cublas/lib/libcublas.so.12' -print -quit 2>/dev/null || true)"
        cudnn_lib="$(find .venv -path '*/nvidia/cudnn/lib/libcudnn.so*' -print -quit 2>/dev/null || true)"

        if [[ -n "$cublas_lib" && -n "$cudnn_lib" ]]; then
            cuda_library_path="$project_root/$(dirname "$cublas_lib"):$project_root/$(dirname "$cudnn_lib")"
        fi
    fi

    if [[ -n "$cuda_library_path" ]]; then
        export LD_LIBRARY_PATH="$cuda_library_path:${LD_LIBRARY_PATH:-}"
        echo "CUDA library path: $cuda_library_path"
    else
        cat >&2 <<'CUDA_HELP'
CUDA was selected, but the Python CUDA runtime libraries were not found.

The project defines these as the "gpu" extra. Try:
  uv sync --extra gpu

Then rerun this command. If CUDA still fails, force CPU with:
  ./run.sh --transcribe --device cpu --compute-type int8

CUDA_HELP
    fi
fi

py_args=(
    "--mode" "$mode"
    "--format" "$format"
    "--bitrate" "$bitrate"
    "--model" "$model"
    "--device" "$device"
    "--compute-type" "$compute_type"
    "--beam-size" "$beam_size"
    "--glossary-file" "$glossary_file"
)

if [[ -n "$sample_rate" ]]; then
    py_args+=("--sample-rate" "$sample_rate")
fi

if [[ "$mono" == "true" ]]; then
    py_args+=("--mono")
fi

if [[ "$overwrite" == "true" ]]; then
    py_args+=("--overwrite")
fi

if [[ -n "$stitch_prefix" ]]; then
    py_args+=("--stitch-prefix" "$stitch_prefix")
fi

if [[ -n "$stitch_output_stem" ]]; then
    py_args+=("--stitch-output-stem" "$stitch_output_stem")
fi

if [[ "$vad" == "false" ]]; then
    py_args+=("--no-vad")
fi

if [[ "$timestamps" == "false" ]]; then
    py_args+=("--no-timestamps")
fi

if [[ "$diarize" == "true" ]]; then
    py_args+=(
        "--diarize"
        "--max-utterance-gap" "$max_utterance_gap"
        "--diarization-chunk-seconds" "$diarization_chunk_seconds"
        "--diarization-overlap-seconds" "$diarization_overlap_seconds"
        "--speaker-match-threshold" "$speaker_match_threshold"
        "--gpu-device-index" "$gpu_device_index"
        "--gpu-pause-temp" "$gpu_pause_temp"
        "--gpu-resume-temp" "$gpu_resume_temp"
        "--gpu-thermal-poll-seconds" "$gpu_thermal_poll_seconds"
    )
    if [[ "$gpu_thermal_guard" == "false" ]]; then
        py_args+=("--no-gpu-thermal-guard")
    fi
    if [[ "$keep_diarization_cache" == "true" ]]; then
        py_args+=("--keep-diarization-cache")
    fi
fi

if [[ -n "$num_speakers" ]]; then
    py_args+=("--num-speakers" "$num_speakers")
fi

if [[ -n "$min_speakers" ]]; then
    py_args+=("--min-speakers" "$min_speakers")
fi

if [[ -n "$max_speakers" ]]; then
    py_args+=("--max-speakers" "$max_speakers")
fi

echo
echo "Device: $device | compute type: $compute_type"
echo "Running: uv run python src/main.py ${py_args[*]}"
echo

uv run python src/main.py "${py_args[@]}"
