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

# Force CPU
./run.sh --convert-transcribe --device cpu --compute-type int8

# Force NVIDIA GPU
./run.sh --convert-transcribe --device cuda --compute-type float16

# Disable timestamps
./run.sh --convert-transcribe --no-timestamps
```

Add campaign-specific names, places, factions, and spellings to `glossary.txt`, one per line. The transcription prompt will include that glossary automatically.

For intsance:
```
# Add campaign-specific words here, one per line.
# Blank lines and lines starting with # are ignored.
```