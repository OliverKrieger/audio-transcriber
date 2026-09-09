To convert and transcribe on Windows:

```powershell
./run.ps1 -convert-transcribe
```

To convert and transcribe on Linux:

```bash
./run.sh --convert-transcribe
```

Useful Linux flags:

```bash
# Convert only: data/input -> data/converted
./run.sh --convert --format mp3

# Transcribe only: data/converted if present, otherwise data/input
./run.sh --transcribe

# Quality-focused default for D&D sessions
./run.sh --convert-transcribe --format flac --mono --sample-rate 16000

# Stitch split recordings with the same prefix into one converted file
./run.sh --convert --format mp3 --stitch-prefix Session_17_

# Force CPU
./run.sh --convert-transcribe --device cpu --compute-type int8

# Force NVIDIA GPU
./run.sh --convert-transcribe --device cuda --compute-type float16

# Disable timestamps
./run.sh --convert-transcribe --no-timestamps
```

Add campaign-specific names, places, factions, and spellings to `glossary.txt`, one per line. The transcription prompt will include that glossary automatically.

`--stitch-prefix` converts all supported files whose names start with that prefix into a single converted output, ordered by each file's modified date/time. For example, `Session_17_part1.mkv`, `Session_17_part2.mkv`, and `Session_17_part3.mkv` become `data/converted/Session_17.mp3` by default. Use `--stitch-output-stem MyOutputName` to choose the output filename without the extension.

For intsance:
```
# Add campaign-specific words here, one per line.
# Blank lines and lines starting with # are ignored.
```
## Speaker diarization

Speaker diarization is optional and uses `pyannote.audio` Community-1 alongside faster-whisper. Whisper still performs the transcription; pyannote detects speaker turns, and the transcript writer aligns word timestamps to those turns and merges adjacent words from the same speaker.

1. Accept the access conditions for `pyannote/speaker-diarization-community-1` on Hugging Face.
2. Create a Hugging Face read token.
3. Create a `.env` file in the project root (it is ignored by git):

```text
HF_TOKEN=hf_your_token_here
```

Run diarization on Linux:

```bash
./run.sh --convert-transcribe --format flac --mono --sample-rate 16000 --diarize
```

If you know the number of people in the recording, supplying it usually helps speaker clustering:

```bash
./run.sh --convert-transcribe --format flac --mono --sample-rate 16000 --diarize --num-speakers 5
```

Or provide a range:

```bash
./run.sh --convert-transcribe --diarize --min-speakers 4 --max-speakers 6
```

PowerShell equivalents:

```powershell
./run.ps1 -convert-transcribe -format flac -mono -sampleRate 16000 -diarize -numSpeakers 5
```

Diarized output looks like:

```text
[00:07:24 -> 00:07:26] Speaker 1: And why do I feel like Ren's got all the money?
[00:07:26 -> 00:07:27] Speaker 2: I've got all the money.
[00:07:28 -> 00:07:31] Speaker 1: Oh, thank... Thank the gods.
```

`--max-utterance-gap` controls how much silence may occur between words before a new transcript line is started, even when pyannote believes the same person is still speaking. The default is 1.5 seconds.

Diarization is opt-in. Without `--diarize`, transcript output remains in the original faster-whisper segment format.

## Long-recording diarization chunking

Speaker diarization is checkpointed and processed in bounded chunks so multi-hour recordings do not require pyannote to hold the whole recording's embedding workload at once.

Defaults:

- Core chunk size: 900 seconds (15 minutes)
- Context overlap: 30 seconds on each side
- Chunk checkpoints: `output/.diarization_cache/<recording>/chunk_XXXX.json`
- Temporary extracted WAV chunks: automatically removed in `finally`; stale scratch data is also removed on the next run after a hard crash
- Completed chunk checkpoints are reused after a failure
- The chunk cache is removed after the final diarized transcript is successfully merged, unless `--keep-diarization-cache` is set

Example using smaller 5-minute chunks if memory is still tight:

```bash
./run.sh --convert-transcribe --format flac --mono --sample-rate 16000 \
  --diarize --num-speakers 5 --diarization-chunk-seconds 300
```

The `--num-speakers` value is treated as the expected speaker count for the whole recording. Individual chunks are allowed to contain fewer active speakers, and speaker embeddings are used to reconcile chunk-local identities into stable `Speaker 1`, `Speaker 2`, etc. labels in the final output.

## Diarization worker isolation

Long recordings are diarized in configurable chunks, and **each chunk runs in a fresh Python subprocess**. This is intentional: when the worker exits, its PyTorch model, CUDA context, cuDNN workspaces, cached tensors, and other GPU allocations are released at the process boundary instead of accumulating across a multi-hour recording.

The existing chunk controls still apply:

```bash
./run.sh --convert-transcribe --format flac --mono --sample-rate 16000 \
  --diarize --num-speakers 5 \
  --diarization-chunk-seconds 300 \
  --diarization-overlap-seconds 30
```

Each completed chunk is atomically checkpointed under `output/.diarization_cache/<recording>/`. If a worker fails, previously completed checkpoints remain and are skipped on the next run. Temporary WAV scratch files are removed in `finally`; stale scratch left by a hard system crash is removed automatically on the next invocation. After a successful final merge, chunk checkpoints are removed unless `--keep-diarization-cache` is supplied.

CUDA workers print allocated/reserved/free GPU memory before model loading, after model loading, and after the chunk so memory behaviour can be inspected directly. Because the worker process then exits, the next chunk starts with a fresh CUDA process state.


### Diarization worker cooldown

Diarization workers are isolated into separate processes. By default the runner now waits **30 seconds** after each completed worker (except the final worker) before starting the next one, allowing the system to cool between sustained inference chunks.

Override the delay with:

```bash
./run.sh --convert-transcribe --format flac --mono --sample-rate 16000 --diarize --num-speakers 5 --diarization-cooldown-seconds 60
```

Use `--diarization-cooldown-seconds 0` to disable the pause.
