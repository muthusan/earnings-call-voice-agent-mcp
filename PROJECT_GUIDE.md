# Project Guide

This guide is for anyone forking the repository and wanting to understand, reproduce, or extend the earnings-call voice-agent workflow.

## Project Overview

The repository implements a local-first MCP server that ingests earnings-call audio and converts it into structured transcripts and analysis artifacts. Connected to a Vocal Bridge voice agent, it enables users to ask spoken questions about earnings-call themes, management sentiment, analyst Q&A, and cross-company comparisons.

The repository also includes a small set of public earnings-call audio files downloaded from company investor relations websites and shared strictly for educational and demonstration purposes.

The core idea is:

1. Process raw earnings-call recordings offline.
2. Save structured artifacts to disk.
3. Let a voice agent query those artifacts through MCP tools during a live conversation.

That separation matters because it keeps live voice responses fast and grounded. The expensive work happens before the demo, and the runtime tools mostly retrieve, rank, summarize, and compare saved evidence.

## End-To-End Flow

### Offline ingestion

For each local audio file:

1. `register_media`
   Save metadata for the local source file.
2. `extract_audio`
   Convert the source media to mono 16k WAV using `ffmpeg`.
3. `transcribe`
   Run `faster-whisper` to generate timestamped transcript segments.
4. `segment_earnings_call`
   Split the call into intro, prepared remarks, and Q&A.
   Infer operator, analyst, and management turns using transcript heuristics.
   Build question-answer pairs for later ranking.
5. `analyze_earnings_call`
   Score tone, identify topic evidence, capture analyst questions, and create bullish/bearish excerpts.
6. `create_session`
   Persist a reusable `session_id` that points to the transcript, segmentation, and analysis artifacts.

### Live voice workflow

When the Vocal Bridge voice agent receives a spoken request, it calls MCP tools such as:

- `resolve_ticker_from_spoken`
- `get_latest_session`
- `get_session_summary`
- `search_evidence`
- `get_qa_pairs`
- `compare_companies`
- `get_time_excerpt`
- `get_speaker_excerpts`

The prompt in [vocal bridge prompt.docx](vocal%20bridge%20prompt.docx) tells the voice agent to rely only on those tool outputs and not on model memory.

## Why The Server Is Organized Around Sessions

`session_id` is the main runtime unit.

A session represents one ingested earnings call and links:

- the original media path
- the transcript JSON
- the segmented call JSON
- the analysis JSON
- metadata like ticker, quarter, and alias

This makes follow-up questions cheap. Once a session exists, the voice agent can stay anchored to it and answer things like:

- "What were the top themes?"
- "What did management say about guidance?"
- "What was the most evasive answer?"
- "Play the part where they talked about margins."

## Storage Artifacts

The generated files under [storage](storage) are intentionally human-inspectable JSON files.

### `storage/uploads`

Metadata records for each registered source file.

### `storage/audio`

Normalized WAV files and metadata created after audio extraction.

### `storage/transcripts`

This is the main analysis output area:

- `tx_*.json`: raw transcript output
- `seg_*.segments.json`: segmented call structure and Q&A pairs
- `an_*.analysis.json`: topic evidence, tone scoring, analyst questions, and signals

### `storage/sessions`

- `sess_*.json`: one file per ingested call
- `index.json`: quick lookup map for `(ticker, quarter, alias) -> session_id`

### `storage/excerpts`

Generated MP3 clips for timestamp or speaker-based playback.

### `storage/logs`

Tool-level execution logs for debugging the live MCP flow.

### What is intentionally included in GitHub

This repository keeps only a small curated subset of generated outputs under version control:

- all files in `storage/excerpts/`
- `storage/transcripts/tx_85154583d811.json`
- `storage/transcripts/seg_8b6418502ca0.segments.json`

The following generated directories are intentionally excluded:

- `storage/audio/`
- `storage/sessions/`
- `storage/logs/`
- `storage/reports/`
- `storage/uploads/`

## Heuristics Used In The Hackathon Version

This project intentionally uses practical heuristics instead of a full production pipeline.

### Speaker and section detection

- Q&A starts are detected from phrases like "your first question comes from"
- prepared remarks start is detected from handoff phrases like "let me turn the call over to"
- analysts are identified from question-like language and analyst-style phrasing
- operators are identified from common operator script patterns
- management is the default role outside obvious analyst/operator turns

### Topic detection

The analysis layer uses regex-style topic buckets such as:

- guidance and outlook
- margins and profitability
- revenue and demand
- pricing and competition
- capex and supply
- AI and compute
- regulatory and geopolitical issues

### Tone analysis

Tone is estimated using word lists for:

- positive language
- negative language
- uncertainty language

This is intentionally simple but useful for a demo where the goal is to compare management tone across calls rather than produce audited sentiment scores.

## Local Setup

### Python dependencies

Install:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### System dependencies

Install `ffmpeg`.

On macOS:

```bash
brew install ffmpeg
```

### Optional Ollama support

The following environment variables are supported:

```bash
export OLLAMA_GENERATE_URL="http://localhost:11434/api/generate"
export MODEL_POLISH="mistral:latest"
export MODEL_COMPARE="nous-hermes2-llama3-32k:latest"
export WHISPER_MODEL_NAME="small"
export MEDIA_PATH="/absolute/path/to/earnings_call_audio"
```

If you want comparison bullets synthesized by a local LLM:

```bash
ollama pull mistral:latest
ollama pull nous-hermes2-llama3-32k:latest
```

## Running The Project

### Offline ingest all registered calls

```bash
python3 server.py --offline_ingest
```

### Offline ingest selected aliases

```bash
python3 server.py --offline_ingest --alias tsla_q4_2025 --alias meta_q4_2025
```

### Start the live server

```bash
python3 server.py
```

This starts:

- MCP on `127.0.0.1:9000/mcp`
- test API on `127.0.0.1:9001`

## Connecting From Vocal Bridge

In the Vocal Bridge web interface:

1. Create a voice agent.
2. Point the MCP connector to `http://127.0.0.1:9000/mcp`.
3. Paste in the prompt from [vocal bridge prompt.docx](vocal%20bridge%20prompt.docx).
4. Make sure the earnings calls you plan to demo have already been ingested.

The intended live flow is:

1. User asks a spoken question.
2. The voice agent resolves the company/session context.
3. The agent calls one or more MCP tools.
4. The agent synthesizes the tool output into a concise spoken response.

## Suggested Improvements If You Fork This

- Replace heuristic speaker labeling with real diarization
- Add embeddings or hybrid retrieval instead of token-overlap search
- Add metadata extraction for company, quarter, and date directly from transcripts
- Expand comparison scoring beyond simple tone/topic aggregation
- Add tests for segmentation and session lookup behavior
- Move media alias configuration into a separate JSON or YAML file

## Reproducibility Notes

- The project currently references local file paths, so forks should update `MEDIA_PATH` or edit `MEDIA_LIBRARY`.
- Existing storage artifacts in the repo can be kept for demo reproducibility, but you can also regenerate them by rerunning offline ingestion.
- Audio clip generation and WAV normalization both depend on `ffmpeg` being available on the system path.
