# Earnings Call Voice Agent MCP Server

This repository contains my January 2026 Vocal Bridge AI hackathon project: an earnings-call analysis MCP server that powers a voice agent in the Vocal Bridge web app.

The repository includes a small set of public earnings-call audio files downloaded from company investor relations websites and shared here strictly for educational and demonstration purposes.

The project has two parts:

1. Offline ingestion
   Convert local earnings-call audio files into transcripts, sectioned call structure, analyst Q&A pairs, topic evidence, tone analysis, and saved session metadata.
2. Voice-agent retrieval
   A Vocal Bridge voice agent calls MCP tools from this server to answer spoken questions about management tone, analyst questions, topic mentions, and cross-company comparisons.

## What The Project Does

- Ingests local earnings-call recordings with `faster-whisper`
- Segments calls into intro, prepared remarks, and Q&A
- Heuristically labels operator, analyst, and management turns
- Extracts analyst questions and management answers
- Builds session-based JSON artifacts for retrieval
- Exposes MCP tools for summary, evidence search, Q&A ranking, excerpts, and peer comparison
- Supports a Vocal Bridge voice agent prompt stored in [vocal bridge prompt.docx](vocal%20bridge%20prompt.docx)

## Repo Layout

- [server.py](server.py): main MCP server and offline ingestion pipeline
- [backup/server.original_2026-03-22.py](backup/server.original_2026-03-22.py): saved copy of the original `server.py` before comments were added
- [earnings_call_audio](earnings_call_audio): source earnings-call media files
- [storage](storage): curated sample outputs used to illustrate the ingestion pipeline
- [PROJECT_GUIDE.md](PROJECT_GUIDE.md): deeper replication guide for people forking this repo
- [requirements.txt](requirements.txt): Python dependencies for the server

## Setup

### 1. Create a Python environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Install system dependencies

`ffmpeg` is required for audio extraction and clip generation.

On macOS with Homebrew:

```bash
brew install ffmpeg
```

### 3. Optional local LLM support with Ollama

The server works without Ollama for ingestion, summaries, and evidence lookup. Ollama is only needed if you want local LLM-generated comparison bullets.

Install Ollama, then optionally pull the models used by the server:

```bash
ollama pull mistral:latest
ollama pull nous-hermes2-llama3-32k:latest
```

### 4. Point the server at your local audio folder

By default, `server.py` expects media files under the repository's `earnings_call_audio/` directory. If your files live elsewhere, override the location with:

```bash
export MEDIA_PATH="/absolute/path/to/your/earnings_call_audio"
```

## Offline Ingestion

To ingest all registered media aliases:

```bash
python3 server.py --offline_ingest
```

To ingest specific calls only:

```bash
python3 server.py --offline_ingest --alias meta_q4_2025 --alias msft_q2_fy2026
```

To also render markdown reports during ingestion:

```bash
python3 server.py --offline_ingest --render
```

The ingestion pipeline is:

1. Register media metadata
2. Extract audio to mono 16k WAV with `ffmpeg`
3. Transcribe with `faster-whisper`
4. Segment into intro, prepared remarks, and Q&A
5. Build heuristic analysis artifacts
6. Save a reusable `session_id` for future voice queries

## Run The MCP Server

Start the server:

```bash
python3 server.py
```

This launches:

- MCP server at `http://127.0.0.1:9000/mcp`
- test API at `http://127.0.0.1:9001`

Useful test endpoints:

- `GET /test/warmup`
- `GET /test/list_media_aliases`
- `POST /test/ingest_alias`
- `POST /test/compare_companies`

## Using It With Vocal Bridge

In Vocal Bridge, create or update your voice agent and connect it to this MCP server endpoint:

```text
http://127.0.0.1:9000/mcp
```

Use the voice-agent prompt from [vocal bridge prompt.docx](vocal%20bridge%20prompt.docx). That prompt tells the agent to:

- use only MCP tool outputs as ground truth
- resolve ticker/session context before answering
- avoid hallucinating missing earnings calls or quarters
- answer follow-up questions from the current session
- compare companies only when the requested calls are actually ingested

## Main MCP Tools

- `list_media_aliases`: show which earnings-call demos are available
- `ingest_earnings_call`: ingest a registered media alias
- `ingest_from_spoken`: resolve an alias from spoken text and ingest it
- `find_sessions`: find ingested sessions by ticker and optionally quarter
- `get_latest_session`: return the latest available ingested session
- `get_session_summary`: return top topics and tone summaries
- `search_evidence`: retrieve grounded passages for a topic
- `get_qa_pairs`: rank direct or evasive Q&A exchanges
- `compare_companies`: compare 2-3 companies for a specific quarter
- `get_time_excerpt`: return transcript text and optional audio clip for a time range
- `get_speaker_excerpts`: collect clips for a named speaker
- `highlights_from_spoken`: resolve a spoken company reference and return highlights

## Storage Layout

The server persists artifacts under [storage](storage):

- `uploads/`: media registration metadata
- `audio/`: normalized WAV files and audio metadata
- `transcripts/`: transcripts, segment JSON, analysis JSON
- `sessions/`: session records and `index.json`
- `reports/`: optional markdown reports
- `excerpts/`: generated MP3 clips
- `logs/`: tool execution log

For this GitHub repo, only a curated subset of generated outputs is included:

- all files in `storage/excerpts/`
- `storage/transcripts/tx_85154583d811.json`
- `storage/transcripts/seg_8b6418502ca0.segments.json`

Runtime-generated folders such as `storage/audio/`, `storage/sessions/`, `storage/logs/`, `storage/reports/`, and `storage/uploads/` are intentionally excluded from version control.

## Notes

- This project is optimized for a local hackathon demo and grounded retrieval, not perfect diarization.
- Speaker labeling is heuristic and based on transcript cues, not a full diarization pipeline.
- Comparison synthesis can optionally use Ollama, but the server still returns deterministic evidence and summaries without it.
