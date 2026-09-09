# run.ps1
# Usage:
#   ./run.ps1 -convert
#   ./run.ps1 -transcribe
#   ./run.ps1 -convert-transcribe
#
# Examples:
#   ./run.ps1 -convert -format mp3
#   ./run.ps1 -convert-transcribe -format mp3 -bitrate 160k
#   ./run.ps1 -transcribe -model large-v3

[CmdletBinding(DefaultParameterSetName = "Transcribe")]
param(
    # Modes (mutually exclusive via parameter sets)
    [Parameter(ParameterSetName = "Convert")]
    [switch]$convert,

    [Parameter(ParameterSetName = "Transcribe")]
    [switch]$transcribe,

    [Parameter(ParameterSetName = "ConvertTranscribe")]
    [Alias("convert-transcribe")]
    [switch]$convertTranscribe,

    # Conversion args (passed to src/main.py)
    [Parameter()]
    [ValidateSet("mp3", "wav", "flac", "m4a", "opus", "ogg")]
    [string]$format = "mp3",

    [Parameter()]
    [string]$bitrate = "160k",

    [Parameter()]
    [int]$sampleRate,

    [Parameter()]
    [switch]$mono,

    [Parameter()]
    [switch]$overwrite,

    [Parameter()]
    [string]$stitchPrefix,

    [Parameter()]
    [string]$stitchOutputStem,

    # Transcription args
    [Parameter()]
    [string]$model = "large-v3",

    [Parameter()]
    [ValidateSet("cpu", "cuda")]
    [string]$device = "cpu",

    [Parameter()]
    [string]$computeType = "int8",

    [Parameter()]
    [int]$beamSize = 5,

    [Parameter()]
    [switch]$noVad,

    [Parameter()]
    [switch]$diarize,

    [Parameter()]
    [int]$numSpeakers,

    [Parameter()]
    [int]$minSpeakers,

    [Parameter()]
    [int]$maxSpeakers,

    [Parameter()]
    [double]$maxUtteranceGap = 1.5,

    [Parameter()]
    [double]$diarizationChunkSeconds = 900,

    [Parameter()]
    [double]$diarizationOverlapSeconds = 30,

    [Parameter()]
    [double]$speakerMatchThreshold = 0.50,

    [Parameter()]
    [switch]$noGpuThermalGuard,

    [Parameter()]
    [int]$gpuDeviceIndex = 0,

    [Parameter()]
    [int]$gpuPauseTemp = 84,

    [Parameter()]
    [int]$gpuResumeTemp = 75,

    [Parameter()]
    [double]$gpuThermalPollSeconds = 1.0,

    [Parameter()]
    [switch]$keepDiarizationCache
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function GetProjectRoot {
    return Split-Path -Parent $PSCommandPath
}

function GetModeFromParameterSet {
    param(
        [Parameter(Mandatory = $true)]
        [string]$ParameterSetName
    )

    switch ($ParameterSetName) {
        "Convert" { return "convert" }
        "ConvertTranscribe" { return "convert-transcribe" }
        default { return "transcribe" }
    }
}

$projectRoot = GetProjectRoot
Set-Location $projectRoot

# Load and run the uv sync guard
. (Join-Path $projectRoot "scripts\UvSyncGuard.ps1")
InvokeUvSyncGuard -ProjectRoot $projectRoot

$mode = GetModeFromParameterSet -ParameterSetName $PSCmdlet.ParameterSetName
Write-Host "Mode: $mode"

# Build args for Python
$pyArgs = @()

$pyArgs += @(
    "--mode", $mode,
    "--format", $format,
    "--bitrate", $bitrate,
    "--model", $model,
    "--device", $device,
    "--compute-type", $computeType,
    "--beam-size", "$beamSize"
)

if ($sampleRate) { $pyArgs += @("--sample-rate", "$sampleRate") }
if ($mono) { $pyArgs += "--mono" }
if ($overwrite) { $pyArgs += "--overwrite" }
if ($stitchPrefix) { $pyArgs += @("--stitch-prefix", "$stitchPrefix") }
if ($stitchOutputStem) { $pyArgs += @("--stitch-output-stem", "$stitchOutputStem") }
if ($noVad) { $pyArgs += "--no-vad" }
if ($diarize) {
    $pyArgs += "--diarize"
    $pyArgs += @(
        "--max-utterance-gap", "$maxUtteranceGap",
        "--diarization-chunk-seconds", "$diarizationChunkSeconds",
        "--diarization-overlap-seconds", "$diarizationOverlapSeconds",
        "--speaker-match-threshold", "$speakerMatchThreshold",
        "--gpu-device-index", "$gpuDeviceIndex",
        "--gpu-pause-temp", "$gpuPauseTemp",
        "--gpu-resume-temp", "$gpuResumeTemp",
        "--gpu-thermal-poll-seconds", "$gpuThermalPollSeconds"
    )
    if ($noGpuThermalGuard) { $pyArgs += "--no-gpu-thermal-guard" }
    if ($keepDiarizationCache) { $pyArgs += "--keep-diarization-cache" }
}
if ($numSpeakers) { $pyArgs += @("--num-speakers", "$numSpeakers") }
if ($minSpeakers) { $pyArgs += @("--min-speakers", "$minSpeakers") }
if ($maxSpeakers) { $pyArgs += @("--max-speakers", "$maxSpeakers") }

Write-Host ""
Write-Host "Running: uv run python src/main.py $($pyArgs -join ' ')"
Write-Host ""

& uv run python src/main.py @pyArgs
if ($LASTEXITCODE -ne 0) {
    throw "src/main.py failed with exit code $LASTEXITCODE"
}
