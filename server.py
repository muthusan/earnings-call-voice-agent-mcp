#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Vocal Bridge earnings-call MCP server.

This server supports two connected workflows:
1. Offline ingestion of local earnings-call audio files into structured JSON artifacts.
2. Online MCP tool calls from a Vocal Bridge voice agent that query those artifacts.

High-level pipeline:
local media -> ffmpeg wav extraction -> Faster Whisper transcription ->
heuristic section/speaker segmentation -> heuristic analysis -> session index

The design intentionally keeps the voice-agent experience grounded in stored
artifacts. Most user-facing tools read from session JSON files rather than
re-running expensive processing during a live conversation.
"""

import os
import json
import uuid
import time
import re
import threading
import subprocess
import hashlib
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import requests
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from fastmcp import FastMCP
from faster_whisper import WhisperModel
import logging
from datetime import datetime
from collections import OrderedDict, defaultdict


# =========================
# Config
# =========================

# Ollama generate endpoint (NOT base url)
OLLAMA_GENERATE_URL = os.getenv("OLLAMA_GENERATE_URL", "http://localhost:11434/api/generate")

MODEL_POLISH = os.getenv("MODEL_POLISH", "mistral:latest")
MODEL_COMPARE = os.getenv("MODEL_COMPARE", "nous-hermes2-llama3-32k:latest")

WHISPER_MODEL_NAME = os.getenv("WHISPER_MODEL_NAME", "small")

BASE = Path(__file__).parent
STORAGE = BASE / "storage"
UPLOADS = STORAGE / "uploads"
AUDIO = STORAGE / "audio"
TRANSCRIPTS = STORAGE / "transcripts"
REPORTS = STORAGE / "reports"
SESSIONS = STORAGE / "sessions"
SESSIONS.mkdir(parents=True, exist_ok=True)

SESSION_INDEX_PATH = SESSIONS / "index.json"
EXCERPTS = STORAGE / "excerpts"
EXCERPTS.mkdir(parents=True, exist_ok=True)

LOG_DIR = STORAGE / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)


RETRIEVAL_CACHE_MAX = int(os.getenv("RETRIEVAL_CACHE_MAX", "24"))  # keep 24 sessions hot for demo
_RETRIEVAL_CACHE: "OrderedDict[str, dict]" = OrderedDict()
_RETRIEVAL_LOCK = threading.Lock()


MEDIA_PATH = os.getenv(
    "MEDIA_PATH",
    "/Users/muthusankar/Documents/Muthu/Learning/vb_voice_agent/mcp_server/earnings_call_audio/",
)

# Demo media registry.
# Each alias maps a spoken/demo-friendly name to a local file and metadata used
# for both ingestion and later session resolution.
MEDIA_LIBRARY: Dict[str, Dict[str, Any]] = {
    "nvda_q3_2025": {
        "path": str(Path(MEDIA_PATH) / "NVDA-Q3-2025.mp4"),
        "ticker": "NVDA",
        "quarter": "Q3 2025",
        "company": "Nvidia",
        "keywords": [
            "nvidia", "nvda", "q3", "3q", "fy2025", "25", "2025", "3rd quarter", "blackwell"
        ],
    },
    "aapl_q1_2025": {
        "path": str(Path(MEDIA_PATH) / "AAPL-Q1-25.mp3"),
        "ticker": "AAPL",
        "quarter": "Q1 2025",
        "company": "Apple",
        "keywords": [
            "aapl", "apple", "q1", "1q", "2025", "25", "fy2025", "1st quarter", "tim cook", "iphone"
        ],
    },
    "gs_q4_2025": {
        "path": str(Path(MEDIA_PATH) / "GS-Q4-2025.m4a"),
        "ticker": "GS",
        "quarter": "Q4 2025",
        "company": "Goldman Sachs",
        "keywords": ["goldman", "goldman sachs", "gs", "q4", "4q", "fy2025", "25", "2025", "4th quarter"],
    },
    "jpm_q4_2025": {
        "path": str(Path(MEDIA_PATH) / "JPM-Q4-2025.m4a"),
        "ticker": "JPM",
        "quarter": "Q4 2025",
        "company": "JPMorgan Chase",
        "keywords": ["jp morgan", "jpm", "q4", "4q", "fy2025", "25", "2025", "4th quarter"],
    },
    "ms_q4_2025": {
        "path": str(Path(MEDIA_PATH) / "MS-Q4-2025.m4a"),
        "ticker": "MS",
        "quarter": "Q4 2025",
        "company": "Morgan Stanley",
        "keywords": ["morgan stanley", "ms", "q4", "4q", "fy2025", "25", "2025", "4th quarter"],
    },
    "meta_q4_2025": {
        "path": str(Path(MEDIA_PATH) / "META-Q4-2025.m4a"),
        "ticker": "META",
        "quarter": "Q4 2025",
        "company": "Meta",
        "keywords": ["meta platform inc", "meta", "meta platform", "q4", "4q", "fy2025", "25", "2025", "4th quarter"],
    },
    "msft_q2_fy2026": {
        "path": str(Path(MEDIA_PATH) / "MSFT-Q2-FY2026.m4a"),
        "ticker": "MSFT",
        "quarter": "Q2 FY2026",
        "company": "Microsoft",
        "keywords": ["microsoft", "msft", "q2", "2q", "fy2026", "26", "2026", "2nd quarter"],
    },
    "tsla_q4_2025": {
        "path": str(Path(MEDIA_PATH) / "TSLA-Q4-2025.m4a"),
        "ticker": "TSLA",
        "quarter": "Q4 2025",
        "company": "Tesla",
        "keywords": ["tesla", "tsla", "q4", "4q", "fy2025", "25", "2025", "4th quarter"],
    },
    "aapl_q4_2025": {
        "path": str(Path(MEDIA_PATH) / "AAPL-Q4-2025.m4a"),
        "ticker": "AAPL",
        "quarter": "Q4 2025",
        "company": "Apple",
        "keywords": ["apple", "aapl", "q4", "4q", "fy2025", "25", "2025", "4th quarter"],
    },
}


for p in [UPLOADS, AUDIO, TRANSCRIPTS, REPORTS, SESSIONS]:
    p.mkdir(parents=True, exist_ok=True)

print("STORAGE DIR:", STORAGE.resolve())


# =========================
# Models (load once)
# =========================

# Whisper is loaded once at startup so individual tool calls do not repeatedly
# pay the model initialization cost. CPU + int8 is a practical choice for local
# demo stability on Apple Silicon.
_whisper_model = WhisperModel(WHISPER_MODEL_NAME, device="cpu", compute_type="int8")


# =========================
# MCP Server
# =========================

mcp = FastMCP("EarningsCallMCP")


# =========================
# Helpers
# =========================

# Tool wrapper logging is written both to stdout and to storage/logs so the
# voice-agent demo can be debugged after a run without reading huge transcript
# payloads.


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "mcp_tools.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
    force=True
)


def _safe_log_value(x, max_len: int = 200):
    """
    Prevent huge logs / accidental transcript dumps.
    """
    try:
        if x is None:
            return None
        if isinstance(x, (int, float, bool)):
            return x
        if isinstance(x, str):
            s = x.replace("\n", " ").strip()
            return s[:max_len] + ("..." if len(s) > max_len else "")
        if isinstance(x, list):
            # keep short lists short
            return [_safe_log_value(v, max_len=max_len) for v in x[:20]]
        if isinstance(x, dict):
            out = {}
            for k, v in list(x.items())[:30]:
                out[str(k)] = _safe_log_value(v, max_len=max_len)
            return out
        return str(x)[:max_len]
    except Exception:
        return "<unloggable>"

def log_tool_event(tool: str, status: str, elapsed_ms: float, meta: dict | None = None, err: str | None = None):
    payload = {
        "tool": tool,
        "status": status,
        "elapsed_ms": round(float(elapsed_ms), 1),
        "meta": _safe_log_value(meta or {}),
    }
    if err:
        payload["error"] = _safe_log_value(err, max_len=500)
    logging.info(json.dumps(payload, ensure_ascii=False))

def _status_from_output(out: dict) -> str:
    if isinstance(out, dict) and "error" in out:
        return "error"
    return "ok"


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"

def _write_json(path: Path, data: Dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")

def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))

def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()

def _norm_ticker(t: str) -> str:
    return (t or "").upper().strip()

def _norm_quarter(q: str) -> str:
    """
    Light normalization of quarter strings for matching.
    """
    s = (q or "").strip().lower()
    s = re.sub(r"\s+", " ", s)

    s = s.replace("first quarter", "q1")
    s = s.replace("second quarter", "q2")
    s = s.replace("third quarter", "q3")
    s = s.replace("fourth quarter", "q4")

    # normalize '1q 2025' -> 'q1 2025'
    s = re.sub(r"\b([1-4])q\b", r"q\1", s)

    # normalize FY spacing
    s = s.replace("fy ", "fy")
    return s.strip()

def _quarter_sort_key(q: str) -> tuple:
    """
    Returns a sortable key for quarters.
    Supports:
      - "Q4 2025"
      - "Q2 FY2026"
      - "2Q FY2026"  (your _norm_quarter should normalize 2q->q2)
    Sort: fiscal/calendar flag, year, quarter number
    """
    s = _norm_quarter(q or "")

    # quarter number
    m = re.search(r"\bq([1-4])\b", s)
    qnum = int(m.group(1)) if m else 0

    is_fy = "fy" in s

    # year: prefer FYyear if present else any 4-digit year
    y = 0
    mfy = re.search(r"fy\s*([0-9]{4})", s)
    if mfy:
        y = int(mfy.group(1))
    else:
        my = re.search(r"\b([0-9]{4})\b", s)
        if my:
            y = int(my.group(1))

    # fiscal "wins" vs calendar if same year appears
    return (1 if is_fy else 0, y, qnum)


def _resolve_ticker_from_spoken_impl(spoken: str) -> Dict[str, Any]:
    """
    Resolve a ticker from a natural-language utterance by scoring MEDIA_LIBRARY
    keywords and company names. This lets the voice agent ask for "Microsoft's
    latest earnings call" without requiring a hard-coded alias.
    """
    s = _norm(spoken)
    best_ticker = None
    best_score = -1.0
    scored = []

    ticker_scores: Dict[str, float] = {}

    for _, meta in MEDIA_LIBRARY.items():
        tkr = _norm_ticker(meta.get("ticker") or "")
        if not tkr:
            continue

        score = 0.0

        # keyword hits
        for k in (meta.get("keywords") or []):
            if _norm(k) in s:
                score += 2.0

        # company name hit
        company = meta.get("company") or ""
        if company and _norm(company) in s:
            score += 3.0

        if score > 0:
            ticker_scores[tkr] = ticker_scores.get(tkr, 0.0) + score

    for tkr, sc in ticker_scores.items():
        scored.append({"ticker": tkr, "score": round(sc, 3)})
        if sc > best_score:
            best_score = sc
            best_ticker = tkr

    scored.sort(key=lambda x: x["score"], reverse=True)

    if not best_ticker or best_score < 2.5:
        return {"error": "No confident ticker match", "spoken": spoken, "candidates": scored[:5]}

    return {"spoken": spoken, "ticker": best_ticker, "score": round(best_score, 3), "candidates": scored[:5]}


def _session_path(session_id: str) -> Path:
    return SESSIONS / f"{session_id}.json"

def _load_session_index() -> dict:
    """
    Load storage/sessions/index.json defensively.
    The server should still run even if the index is missing or partially
    corrupted, so failures fall back to an empty dict.
    """
    if not SESSION_INDEX_PATH.exists():
        return {}

    try:
        raw = SESSION_INDEX_PATH.read_text(encoding="utf-8")
        if not raw.strip():
            return {}
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}
    except Exception as e:
        # Don't crash the server if index.json is corrupt.
        # Optional: log this.
        logging.warning(f"Failed to load session index (using empty). path={SESSION_INDEX_PATH} err={e!r}")
        return {}


def _save_session_index(idx: dict) -> None:
    """
    Save the session index atomically so a crash during write does not leave a
    half-written JSON file behind.
    """
    try:
        SESSION_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = SESSION_INDEX_PATH.with_suffix(".json.tmp")

        payload = json.dumps(idx or {}, indent=2)
        tmp.write_text(payload, encoding="utf-8")

        # Atomic on POSIX; on Windows replace() is also atomic-ish for same volume.
        tmp.replace(SESSION_INDEX_PATH)
    except Exception as e:
        # Optional: log this. You may want to raise in dev, but not in prod.
        logging.error(f"Failed to save session index. path={SESSION_INDEX_PATH} err={e!r}")
        raise
    
def _scan_sessions_fallback(ticker: str, quarter: str | None = None, limit: int = 50) -> list[dict]:
    """
    Slow but reliable fallback when sessions/index.json misses or goes stale.
    We scan individual session records directly and rebuild enough metadata to
    answer session-discovery calls.
    """
    tkr = _norm_ticker(ticker)
    qtr_norm = _norm_quarter(quarter) if quarter else None

    matches: list[dict] = []
    for p in SESSIONS.glob("sess_*.json"):
        try:
            sess = _read_json(p)
        except Exception:
            continue

        if _norm_ticker(sess.get("ticker")) != tkr:
            continue

        if qtr_norm:
            # Prefer stored quarter_norm if present; else derive from quarter
            sess_qn = sess.get("quarter_norm") or _norm_quarter(sess.get("quarter") or "")
            if sess_qn != qtr_norm:
                continue

        matches.append({
            "session_id": sess.get("session_id"),
            "ticker": sess.get("ticker"),
            "quarter": sess.get("quarter"),
            "quarter_norm": sess.get("quarter_norm") or _norm_quarter(sess.get("quarter") or ""),
            "quarter_sort": sess.get("quarter_sort") or _quarter_sort_key(sess.get("quarter") or ""), 
            "media_alias": sess.get("media_alias"),
            "media_path": sess.get("media_path"),
            "analysis_id": sess.get("analysis_id"),
            "transcript_id": sess.get("transcript_id"),
            "segment_id": sess.get("segment_id"),
            "created_at": sess.get("created_at"),
        })

    matches.sort(key=lambda x: x.get("created_at", 0) or 0, reverse=True)
    return matches[: max(1, min(int(limit), 100))]
    

def _call_key(ticker: str, quarter: str, media_alias: str) -> str:
    media_alias = (media_alias or "").strip()
    return f"{_norm_ticker(ticker)}|{_norm_quarter(quarter)}|{media_alias}"

def _load_session(session_id: str) -> Dict[str, Any]:
    p = _session_path(session_id)
    if not p.exists():
        return {"error": f"Unknown session_id: {session_id}"}
    return _read_json(p)

def _file_fingerprint(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def _file_already_ingested(p: Path) -> Dict[str, Any] | None:
    """
    Returns a minimal session-like dict if exact file hash was ingested before, else None.
    """
    if not p.exists():
        return None

    target = _file_fingerprint(p)

    for sess_file in SESSIONS.glob("sess_*.json"):
        try:
            sess = _read_json(sess_file)
        except Exception:
            continue
        if sess.get("file_hash") == target:
            return {
                "session_id": sess.get("session_id"),
                "ticker": sess.get("ticker"),
                "quarter": sess.get("quarter"),
                "media_alias": sess.get("media_alias"),
                "media_path": sess.get("media_path"),
            }
    return None

def _create_session(
    ticker: str,
    quarter: str,
    transcript_id: str,
    segment_id: str,
    analysis_id: str,
    media_alias: str | None = None,
    media_path: str | None = None,
) -> Dict[str, Any]:
    # A session is the durable handle the voice agent uses later. It ties one
    # ingested media file to the transcript, segmentation, and analysis outputs.
    session_id = _new_id("sess")
    rec = {
        "session_id": session_id,
        "ticker": _norm_ticker(ticker),
        "quarter": quarter,
        "quarter_norm": _norm_quarter(quarter),
        "quarter_sort": _quarter_sort_key(quarter),  # ✅ ADD THIS
        "media_alias": media_alias,
        "media_path": media_path,
        "transcript_id": transcript_id,
        "segment_id": segment_id,
        "analysis_id": analysis_id,
        "file_hash": _file_fingerprint(Path(media_path)) if media_path else None,
        "created_at": time.time(),
    }
    _write_json(_session_path(session_id), rec)
    return rec


def _safe_filename(s: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9._-]+", "_", (s or "").strip())
    return s[:120] if s else "clip"

def _ffmpeg_clip(input_path: Path, start_sec: float, end_sec: float, out_path: Path) -> None:
    """
    Cut a short excerpt from the original media file and re-encode to mp3 so
    clips are lightweight and consistent for demo playback.
    """
    start_sec = float(max(0.0, start_sec))
    end_sec = float(max(start_sec, end_sec))
    dur = end_sec - start_sec

    if dur <= 0.05:
        raise ValueError("Clip duration too short")

    cmd = [
    "ffmpeg", "-y",
    "-i", str(input_path),
    "-ss", f"{start_sec:.3f}",
    "-t", f"{dur:.3f}",
    "-vn",
    "-ac", "1",
    "-ar", "16000",
    "-c:a", "libmp3lame",
    "-b:a", "64k",
    str(out_path),
]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        stderr = (e.stderr or "")[:4000]
        stdout = (e.stdout or "")[:2000]
        raise RuntimeError(f"ffmpeg clip failed (code {e.returncode}). stderr:\n{stderr}\nstdout:\n{stdout}")

def _segments_for_session(session_id: str) -> dict:
    # Most live tools start from a session_id, so this helper centralizes the
    # lookup from session metadata to the saved segmentation artifact.
    sess = _load_session(session_id)
    if "error" in sess:
        return sess
    seg_id = sess.get("segment_id")
    if not seg_id:
        return {"error": f"Session {session_id} has no segment_id"}
    p = TRANSCRIPTS / f"{seg_id}.segments.json"
    if not p.exists():
        return {"error": f"Missing segments file: {p}"}
    return _read_json(p)

def _media_path_for_session(session_id: str) -> dict:
    sess = _load_session(session_id)
    if "error" in sess:
        return sess
    media_path = sess.get("media_path")
    if not media_path:
        return {"error": f"Session {session_id} has no media_path saved. (Store media_path in _create_session.)"}
    p = Path(media_path).expanduser()
    if not p.exists():
        return {"error": f"Media file not found: {p}"}
    return {"path": p, "session": sess}

def _overlaps(a0: float, a1: float, b0: float, b1: float) -> bool:
    if a0 is None or a1 is None or b0 is None or b1 is None:
        return False
    a0, a1, b0, b1 = float(a0), float(a1), float(b0), float(b1)
    return (a0 < b1) and (a1 > b0)

def _collect_segments_in_window(seg_json: dict, start_sec: float, end_sec: float) -> list[dict]:
    out = []
    for sec_name in ("intro", "prepared", "qa"):
        for s in (seg_json.get(sec_name) or []):
            st = s.get("start")
            en = s.get("end")
            if st is None or en is None:
                continue
            if _overlaps(float(st), float(en), float(start_sec), float(end_sec)):
                out.append(s)
    out.sort(key=lambda x: float(x.get("start") or 0.0))
    return out

def _speaker_tags_exist(seg_json: dict) -> bool:
    # "speaker" comes from "Name: ..." extraction in your classify()
    for sec_name in ("intro", "prepared", "qa"):
        for s in (seg_json.get(sec_name) or []):
            sp = s.get("speaker")
            if sp is not None and str(sp).strip():
                return True
    return False

BAD_SPEAKER_TOKENS = {"operator", "unidentified", "unknown"}

def _collect_segments_by_speaker(seg_json: dict, speaker_query: str) -> list[dict]:
    # Speaker tags are heuristic and partial, so matching is intentionally
    # permissive to make voice queries like "play Jensen's answer" work.
    q = (speaker_query or "").strip().lower()
    if not q:
        return []

    out = []

    for sec_name in ("intro", "prepared", "qa"):
        for s in (seg_json.get(sec_name) or []):
            sp = (s.get("speaker") or "").strip().lower()
            role = (s.get("role") or "").strip().lower()

            if not sp:
                continue

            # Exclude obvious non-speakers
            if any(tok in sp for tok in BAD_SPEAKER_TOKENS):
                continue

            # Optional but STRONGLY recommended:
            # only allow management speech for speaker excerpts
            if role and role != "management":
                continue

            # Demo-friendly partial match
            if q in sp:
                out.append(s)

    out.sort(key=lambda x: float(x.get("start") or 0.0))
    return out


def _same_speaker_label(a: str | None, b: str | None) -> bool:
    """
    Returns True if two speaker labels are compatible.
    Handles cases like:
    - "Jensen" vs "Jensen Huang"
    - missing speaker tags
    """
    a = (a or "").strip().lower()
    b = (b or "").strip().lower()

    if not a or not b:
        return True  # be permissive if one is missing

    return a == b or a in b or b in a

def _merge_segments_timewise(segs: list[dict], gap_sec: float = 2.0) -> list[dict]:
    """
    Merge adjacent speaker turns into larger clips when the time gap is small
    and the speaker label appears compatible. This produces more natural audio
    excerpts for playback than returning every tiny segment separately.
    """
    if not segs:
        return []

    merged = []
    cur = {
        "start": float(segs[0].get("start") or 0.0),
        "end": float(segs[0].get("end") or 0.0),
        "speaker": segs[0].get("speaker"),
        "segments": [segs[0]],
    }

    for s in segs[1:]:
        st = float(s.get("start") or 0.0)
        en = float(s.get("end") or st)
        prev_end = float(cur["end"])

        if (
            st - prev_end <= float(gap_sec)
            and _same_speaker_label(cur.get("speaker"), s.get("speaker"))
        ):
            cur["end"] = max(prev_end, en)
            cur["segments"].append(s)
        else:
            merged.append(cur)
            cur = {
                "start": st,
                "end": en,
                "speaker": s.get("speaker"),
                "segments": [s],
            }

    merged.append(cur)
    return merged


def _chunk_text(chunk: dict) -> str:
    parts = []
    for s in (chunk.get("segments") or []):
        t = (s.get("text") or "").strip()
        if t:
            parts.append(t)
    return " ".join(parts).strip()


def _analysis_path_from_session(sess: dict) -> Path:
    return TRANSCRIPTS / f"{sess.get('analysis_id')}.analysis.json"

def _segments_path_from_session(sess: dict) -> Path:
    return TRANSCRIPTS / f"{sess.get('segment_id')}.segments.json"

def _safe_mtime(p: Path) -> float:
    try:
        return float(p.stat().st_mtime)
    except Exception:
        return 0.0

def _lru_get(session_id: str) -> dict | None:
    with _RETRIEVAL_LOCK:
        rec = _RETRIEVAL_CACHE.get(session_id)
        if rec is None:
            return None
        _RETRIEVAL_CACHE.move_to_end(session_id, last=True)
        return rec

def _lru_put(session_id: str, rec: dict) -> None:
    with _RETRIEVAL_LOCK:
        _RETRIEVAL_CACHE[session_id] = rec
        _RETRIEVAL_CACHE.move_to_end(session_id, last=True)
        while len(_RETRIEVAL_CACHE) > RETRIEVAL_CACHE_MAX:
            _RETRIEVAL_CACHE.popitem(last=False)

def _build_inv_index(texts: list[str]) -> tuple[dict[str, list[int]], list[set[str]]]:
    """
    Returns:
      inv: token -> [doc_ids]
      kws: list of token sets per doc_id
    """
    inv = defaultdict(list)
    kws: list[set[str]] = []
    for i, t in enumerate(texts):
        s = _keyword_set(t or "")
        kws.append(s)
        for w in s:
            inv[w].append(i)
    return dict(inv), kws

def _get_or_build_retrieval_cache(session_id: str) -> dict:
    """
    Build an in-memory retrieval cache for one session.

    The voice agent often asks follow-up questions against the same call, so we
    cache token sets and inverted indexes over evidence, QA pairs, and raw
    segments. The cache self-invalidates whenever the underlying JSON files
    change on disk.
    """
    sess = _load_session(session_id)
    if "error" in sess:
        return sess

    an_path = _analysis_path_from_session(sess)
    seg_path = _segments_path_from_session(sess)

    an_mtime = _safe_mtime(an_path)
    seg_mtime = _safe_mtime(seg_path)

    cached = _lru_get(session_id)
    if cached and cached.get("analysis_mtime") == an_mtime and cached.get("segments_mtime") == seg_mtime:
        return cached

    # Load once
    analysis = _load_analysis_by_session(sess)
    if "error" in analysis:
        return analysis

    segments = _load_segments_by_session(sess)
    # segments might be missing in some edge cases; don't fail retrieval entirely
    if "error" in segments:
        segments = None

    # --- Evidence cache ---
    evidence = analysis.get("evidence") or []
    evidence_texts = [(e.get("text") or "") for e in evidence]
    ev_inv, ev_kws = _build_inv_index(evidence_texts)

    # --- QA cache ---
    qa_pairs = analysis.get("qa_pairs_scored") or []
    qa_texts = [f"{p.get('question','')} {p.get('answer','')}".strip() for p in qa_pairs]
    qa_inv, qa_kws = _build_inv_index(qa_texts)

    # --- Segments pool cache (for source='segments') ---
    seg_pool = []
    seg_pool_texts = []
    if isinstance(segments, dict):
        for sec_name in ("intro", "prepared", "qa"):
            for s in (segments.get(sec_name) or []):
                txt = (s.get("text") or "").strip()
                if not txt:
                    continue
                seg_pool.append(s)
                seg_pool_texts.append(txt)
    seg_inv, seg_kws = _build_inv_index(seg_pool_texts)

    rec = {
        "session_id": session_id,
        "analysis_mtime": an_mtime,
        "segments_mtime": seg_mtime,
        "analysis": analysis,
        "evidence": evidence,
        "ev_inv": ev_inv,
        "ev_kws": ev_kws,
        "qa_pairs": qa_pairs,
        "qa_inv": qa_inv,
        "qa_kws": qa_kws,
        "seg_pool": seg_pool,
        "seg_inv": seg_inv,
        "seg_kws": seg_kws,
    }
    _lru_put(session_id, rec)
    return rec


# =========================
# Ollama utilities
# =========================

# Ollama is optional. The deterministic retrieval/summarization tools work
# without it, while comparison bullets can optionally use a local LLM for a
# cleaner voice-friendly synthesis.

def choose_model(task: str, num_companies: int) -> str:
    task = (task or "").lower().strip()
    if num_companies >= 2 or task in {"compare", "versus", "vs", "peers"}:
        return MODEL_COMPARE
    return MODEL_POLISH

def ollama_generate(
    model: str,
    prompt: str,
    system: Optional[str] = None,
    temperature: float = 0.2,
    top_p: float = 0.9,
    num_predict: int = 350,
    timeout_sec: int = 120,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "top_p": top_p,
            "num_predict": num_predict,
        },
    }
    if system:
        payload["system"] = system

    t0 = time.time()
    r = requests.post(OLLAMA_GENERATE_URL, json=payload, timeout=timeout_sec)
    r.raise_for_status()
    data = r.json()
    data["_elapsed_sec"] = round(time.time() - t0, 3)
    data["_model"] = model
    return data

def warmup_models(timeout_sec: int = 120) -> Dict[str, Any]:
    # A small helper endpoint used before demos so the first user request does
    # not pay the model cold-start penalty.
    out: Dict[str, Any] = {}
    for m in [MODEL_POLISH, MODEL_COMPARE]:
        try:
            resp = ollama_generate(
                model=m,
                system="You are warming up. Reply with 'ok'.",
                prompt="warmup",
                temperature=0.0,
                num_predict=5,
                timeout_sec=timeout_sec,
            )
            out[m] = {"ok": True, "elapsed": resp.get("_elapsed_sec")}
        except Exception as e:
            out[m] = {"ok": False, "error": str(e)}
    return out


# =========================
# Segmentation + analysis heuristics
# =========================

# These rules drive the offline structuring step. They are heuristic by design:
# fast enough for a hackathon demo, grounded in transcript text, and easy to
# inspect in saved JSON artifacts.

QA_HARD_START_PATTERNS = [
    r"\b(your|our)\s+(first|next)\s+question\s+comes\s+from\b",
    r"\bwe\s+will\s+now\s+open\s+the\s+call\s+for\s+questions\b",
    r"\boperator[, ]+would\s+you\s+please\b.*\bquestions\b",
    r"\byour\s+line\s+is\s+open\b",
    r"\bwe('ll| will)\s+(now\s+)?(take|open)\s+(it\s+up\s+for\s+)?questions\b",
    r"\b(q\s*&\s*a|question[- ]and[- ]answer)\b",
]

OPERATOR_PATTERNS = [
    r"\boperator\b",
    r"ladies and gentlemen",
    r"at this time",
    r"our first question comes from",
    r"your line is open",
    r"please limit (yourself|yourselves)",
    r"this concludes",
    r"\byour (first|next|final) question comes from\b",
    r"\bto ask a question[, ]+press\b",
    r"\bwe'll pause for just a moment\b",
    r"\bcompile the q&a roster\b",
]

PREPARED_START_PATTERNS = [
    r"\blet me turn (the call )?over to\b",
    r"\bi will now turn (the call )?over to\b",
    r"\bwith that[, ]+let me turn\b",
]

ANALYST_PATTERNS = [
    "thanks for taking my question",
    "thank you for taking my question",
    "thanks for the question",
    "good afternoon",
    r"\bthanks for taking (my|the) question\b",
    r"\bthank you for taking (my|the) question\b",
    r"\bi have (a|some) question(s)?\b",
    r"\b(i )?wanted to ask\b",
    r"\b(i )?was hoping you could\b",
    r"\bcan you (talk|help)\b",
    r"\bfirst of all\b",
]

SPEAKER_TAG_RE = re.compile(r"^\s*([A-Za-z][A-Za-z0-9 .,'\-&]{1,60})\s*[:\-]\s+(.*)$")

QUESTION_CUES = [
    "could you", "can you", "would you", "how should we", "help us understand",
    "what are you seeing", "what's the outlook", "what is the outlook",
    "any color", "any thoughts", "how do you think", "why did", "what drove",
    "guidance", "going forward", "next quarter", "fiscal", "margin", "demand",
]
QUESTION_RE = re.compile(r"\?\s*$")

TOPIC_PATTERNS = {
    "guidance_outlook": [
        r"\bguidance\b", r"\boutlook\b", r"\bexpect\b", r"\bforecast\b", r"\bnext quarter\b", r"\bfull year\b",
        r"\braise(d)?\b", r"\blower(ed)?\b", r"\breaffirm\b",
    ],
    "margins_profitability": [
        r"\bgross margin\b", r"\boperating margin\b", r"\bmargin(s)?\b", r"\bprofit(ability)?\b",
        r"\boperating leverage\b", r"\bcost(s)?\b", r"\bexpense(s)?\b",
    ],
    "revenue_demand": [
        r"\brevenue\b", r"\bsales\b", r"\bdemand\b", r"\borders\b", r"\bbacklog\b", r"\bpipeline\b",
        r"\bbookings\b", r"\butilization\b",
    ],
    "pricing_competition": [
        r"\bprice\b", r"\bpricing\b", r"\bcompetition\b", r"\bcompetitive\b", r"\bmarket share\b",
    ],
    "capex_supply": [
        r"\bcapex\b", r"\bcapacity\b", r"\bsupply\b", r"\binventory\b", r"\blead time\b",
        r"\bconstraint(s)?\b",
    ],
    "ai_compute": [
        r"\bai\b", r"\bgpu\b", r"\baccelerator\b", r"\btraining\b", r"\binference\b",
        r"\bdata center\b", r"\bcompute\b",
    ],
    "regulatory_geo": [
        r"\bexport\b", r"\brestriction\b", r"\bsanction\b", r"\bregulat(or|ion)\b",
        r"\bchina\b", r"\bgeopolitic(al)?\b",
    ],
}

POS_WORDS = {"strong", "record", "improving", "better", "confidence", "confident", "momentum", "excited", "robust", "solid", "tailwind", "accelerating"}
NEG_WORDS = {"weak", "pressure", "challenging", "headwind", "uncertain", "uncertainty", "soft", "decline", "lower", "down", "risk", "concern", "constrained", "constraint"}
UNCERTAINTY_WORDS = {"maybe", "might", "could", "approximately", "range", "uncertain", "uncertainty", "not sure", "depends", "dynamic", "volatile"}

NUM_RE = re.compile(r"\b\d+(\.\d+)?%?\b")
WORD_RE = re.compile(r"[a-zA-Z]+")

def _ffmpeg_extract_to_wav(input_path: Path, output_path: Path) -> None:
    cmd = [
        "ffmpeg", "-y",
        "-i", str(input_path),
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-c:a", "pcm_s16le",
        str(output_path),
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        stderr = (e.stderr or "")[:4000]
        stdout = (e.stdout or "")[:2000]
        raise RuntimeError(f"ffmpeg failed (code {e.returncode}). stderr:\n{stderr}\nstdout:\n{stdout}")

def _extract_speaker_tag(text: str) -> Tuple[str | None, str]:
    m = SPEAKER_TAG_RE.match(text.strip())
    if not m:
        return None, text.strip()
    return m.group(1).strip(), m.group(2).strip()

def _looks_like_operator(text: str) -> bool:
    t = text.lower()
    return any(re.search(p, t) for p in OPERATOR_PATTERNS)

def _looks_like_question(text: str) -> bool:
    t = text.lower()
    if QUESTION_RE.search(text.strip()):
        return True
    hits = sum(1 for c in QUESTION_CUES if c in t)
    return hits >= 1

def _find_qa_start_index(segments: list[dict]) -> int | None:
    for i, seg in enumerate(segments):
        t = (seg.get("text") or "").lower()
        if any(re.search(p, t) for p in QA_HARD_START_PATTERNS):
            return i
    return None

def _find_prepared_start_index(segments: list[dict]) -> int | None:
    for i, seg in enumerate(segments):
        t = (seg.get("text") or "").lower()
        if any(re.search(p, t) for p in PREPARED_START_PATTERNS):
            return i
    return None

def _extract_named_analyst_from_operator(text: str) -> str | None:
    m = re.search(r"question comes from\s+(.+?)\s+with\b", text, flags=re.I)
    if m:
        return m.group(1).strip()
    m = re.search(r"question comes from\s+(.+?)\.\s+your line is open", text, flags=re.I)
    if m:
        return m.group(1).strip()
    return None

def _topic_hits(text: str) -> dict:
    t = text.lower()
    hits = {}
    for topic, pats in TOPIC_PATTERNS.items():
        score = 0
        for p in pats:
            if re.search(p, t):
                score += 1
        if score:
            hits[topic] = score
    return hits

def _simple_tone(text: str) -> dict:
    t = text.lower()
    pos = sum(1 for w in POS_WORDS if w in t)
    neg = sum(1 for w in NEG_WORDS if w in t)
    unc = sum(1 for w in UNCERTAINTY_WORDS if w in t)

    score = pos - neg
    if score >= 2:
        label = "positive"
    elif score <= -2:
        label = "negative"
    else:
        label = "neutral"

    base_conf = 0.55
    conf = min(0.9, max(0.35, base_conf + 0.1 * abs(score) - 0.05 * unc))
    return {"label": label, "confidence": round(conf, 2), "pos": pos, "neg": neg, "uncertainty": unc}

def _keyword_set(text: str) -> set[str]:
    words = WORD_RE.findall((text or "").lower())
    stop = {"the","and","a","an","to","of","in","for","on","with","we","you","it","that","this","is","are","was","were","be","as","at","from","by","or","our"}
    return {w for w in words if len(w) >= 4 and w not in stop}

def _answer_quality(question: str, answer: str) -> dict:
    qk = _keyword_set(question)
    ak = _keyword_set(answer)
    overlap = len(qk & ak)
    denom = max(1, len(qk))
    directness = overlap / denom

    uncertainty = sum(1 for w in UNCERTAINTY_WORDS if w in (answer or "").lower())
    specificity = len(NUM_RE.findall(answer or ""))

    answer_len = len((answer or "").split())
    evasive = (answer_len >= 80 and directness < 0.2)

    return {
        "directness": round(directness, 2),
        "uncertainty": int(uncertainty),
        "specificity": int(specificity),
        "answer_words": int(answer_len),
        "evasive": bool(evasive),
    }

def _score_match(query: str, text: str, topics: Dict[str, int] | None = None) -> float:
    qk = _keyword_set(query)
    tk = _keyword_set(text)
    overlap = len(qk & tk)
    literal_bonus = 1.0 if any(w in (text or "").lower() for w in qk) else 0.0
    topic_bonus = 0.2 * sum((topics or {}).values())
    return overlap + literal_bonus + topic_bonus

def _build_qa_pairs(qa_turns: list[dict]) -> list[dict]:
    # Convert a flat sequence of Q&A section turns into analyst-question /
    # management-answer pairs that later tools can rank for directness,
    # evasiveness, and topic relevance.
    pairs: list[dict] = []

    cur_q_turns: list[dict] = []
    cur_a_turns: list[dict] = []
    cur_analyst_name: str | None = None
    pre_question_mgmt: list[dict] = []

    def _flush_pair():
        nonlocal cur_q_turns, cur_a_turns, cur_analyst_name, pre_question_mgmt
        if not cur_q_turns and not cur_a_turns:
            cur_analyst_name = None
            return

        q_text = " ".join(t["text"].strip() for t in cur_q_turns if t.get("text")).strip()
        a_text = " ".join(t["text"].strip() for t in cur_a_turns if t.get("text")).strip()

        mgmt_names = []
        seen = set()
        for t in cur_a_turns:
            nm = (t.get("speaker") or "").strip()
            if nm and nm.lower() not in seen:
                seen.add(nm.lower())
                mgmt_names.append(nm)

        start_candidates = [t.get("start") for t in (cur_q_turns + cur_a_turns) if t.get("start") is not None]
        end_candidates = [t.get("end") for t in (cur_q_turns + cur_a_turns) if t.get("end") is not None]

        pairs.append({
            "pair_id": f"qa_{len(pairs)+1:04d}",
            "analyst": cur_analyst_name,
            "question": q_text if q_text else None,
            "management": mgmt_names,
            "answer": a_text if a_text else None,
            "pre_question_management_turns": pre_question_mgmt,
            "question_turns": cur_q_turns,
            "answer_turns": cur_a_turns,
            "start": float(min(start_candidates)) if start_candidates else None,
            "end": float(max(end_candidates)) if end_candidates else None,
        })

        cur_q_turns = []
        cur_a_turns = []
        pre_question_mgmt = []
        cur_analyst_name = None

    ANALYST_RES = [re.compile(p, re.I) if p.startswith(r"\b") else re.compile(re.escape(p), re.I) for p in ANALYST_PATTERNS]

    for t in qa_turns:
        role = (t.get("role") or "").lower()
        text_raw = (t.get("text") or "").strip()
        speaker = (t.get("speaker") or "").strip() or None

        if role == "operator" or _looks_like_operator(text_raw):
            if cur_q_turns or cur_a_turns:
                _flush_pair()
            name = _extract_named_analyst_from_operator(text_raw)
            pre_question_mgmt = []
            if name:
                cur_analyst_name = name
            continue

        if role == "analyst":
            if cur_a_turns:
                _flush_pair()
            cur_q_turns.append(t)
            if not cur_analyst_name:
                cur_analyst_name = speaker
            continue

        if role == "management":
            if not cur_q_turns:
                pre_question_mgmt.append(t)
                continue
            cur_a_turns.append(t)
            continue

        # unknown: infer
        if _looks_like_question(text_raw) or any(r.search(text_raw) for r in ANALYST_RES):
            if cur_a_turns:
                _flush_pair()
            cur_q_turns.append(t)
            if not cur_analyst_name:
                cur_analyst_name = speaker
        else:
            if cur_q_turns:
                cur_a_turns.append(t)

    if cur_q_turns or cur_a_turns:
        _flush_pair()

    pairs = [p for p in pairs if p.get("question")]
    return pairs


# =========================
# Core pipeline implementations
# =========================

# The offline ingestion path is deliberately decomposed into small stages so the
# same internals can be exposed as MCP tools for debugging and demo workflows.

def _register_media_impl(
    source_type: str,
    local_path: Optional[str] = None,
    ticker: Optional[str] = None,
    quarter: Optional[str] = None,
    notes: Optional[str] = None,
) -> Dict[str, Any]:
    # Record the local source file and metadata before any processing starts.
    media_id = _new_id("media")
    record = {
        "media_id": media_id,
        "source_type": source_type,
        "local_path": local_path,
        "ticker": ticker,
        "quarter": quarter,
        "notes": notes,
    }
    _write_json(UPLOADS / f"{media_id}.json", record)
    return record

def _extract_audio_impl(media_id: str) -> Dict[str, Any]:
    # Normalize arbitrary source media into a mono 16k WAV file for Whisper.
    meta_path = UPLOADS / f"{media_id}.json"
    if not meta_path.exists():
        return {"error": f"Unknown media_id: {media_id}"}

    meta = _read_json(meta_path)
    if not meta.get("local_path"):
        return {"error": "media_id has no local_path"}

    input_path = Path(meta["local_path"]).expanduser()
    if not input_path.exists():
        return {"error": f"File not found: {input_path}"}

    audio_id = _new_id("audio")
    out_path = AUDIO / f"{audio_id}.wav"
    _ffmpeg_extract_to_wav(input_path, out_path)

    out = {"audio_id": audio_id, "audio_path": str(out_path), "from_media_id": media_id}
    _write_json(AUDIO / f"{audio_id}.json", out)
    return out

def _transcribe_impl(audio_id: str, diarize: bool = True) -> Dict[str, Any]:
    # The pipeline currently stores "speaker_id: unknown" for each Whisper
    # segment. Later heuristics infer speaker/role labels from transcript text.
    meta_path = AUDIO / f"{audio_id}.json"
    if not meta_path.exists():
        return {"error": f"Unknown audio_id: {audio_id}"}

    meta = _read_json(meta_path)
    audio_path = Path(meta["audio_path"])
    if not audio_path.exists():
        return {"error": f"Audio file not found: {audio_path}"}

    t0 = time.time()
    segments_iter, info = _whisper_model.transcribe(
        str(audio_path),
        language="en",
        vad_filter=True,
        beam_size=5,
        best_of=5,
        temperature=0.0,
    )

    segments = []
    full_text_parts = []

    for s in segments_iter:
        text = (s.text or "").strip()
        if not text:
            continue
        segments.append({
            "start": float(s.start),
            "end": float(s.end),
            "speaker_id": "unknown",
            "text": text,
        })
        full_text_parts.append(text)

    transcript_id = _new_id("tx")
    transcript = {
        "transcript_id": transcript_id,
        "audio_id": audio_id,
        "diarize_requested": diarize,
        "language": getattr(info, "language", "en"),
        "duration": getattr(info, "duration", None),
        "segments": segments,
        "text": " ".join(full_text_parts),
        "meta": {
            "model": WHISPER_MODEL_NAME,
            "device": "cpu",
            "compute_type": "int8",
            "elapsed_sec": round(time.time() - t0, 2),
        }
    }

    _write_json(TRANSCRIPTS / f"{transcript_id}.json", transcript)
    return transcript

def _segment_earnings_call_impl(transcript_id: str) -> Dict[str, Any]:
    # Split the transcript into intro, prepared remarks, and Q&A, then attach
    # heuristic speaker/role labels and build structured QA pairs.
    path = TRANSCRIPTS / f"{transcript_id}.json"
    if not path.exists():
        return {"error": f"Unknown transcript_id: {transcript_id}"}

    tx = _read_json(path)
    segments_in = tx.get("segments", [])
    if not segments_in:
        return {"error": f"Transcript {transcript_id} has no segments"}

    prep_start_idx = _find_prepared_start_index(segments_in)
    qa_start_idx = _find_qa_start_index(segments_in)

    intro_out: list[dict] = []
    prepared_out: list[dict] = []
    qa_out: list[dict] = []

    participants = {"analysts": {}, "management": {}, "operator": {}, "unknown": {}}

    def add_participant(role: str, name: str | None):
        if not name:
            return
        n = name.strip()
        if not n:
            return
        key = n.lower()
        if key in {"unknown", "speaker", "speaker_00", "speaker_01"}:
            return
        if role not in participants:
            role = "unknown"
        participants[role][key] = n

    ANALYST_RES = [re.compile(p, re.I) if p.startswith(r"\b") else re.compile(re.escape(p), re.I) for p in ANALYST_PATTERNS]

    def classify(seg: dict, section: str) -> dict:
        # Classify each segment using lightweight cues such as operator phrases,
        # question wording, and speaker tags like "Name: ...".
        text_raw = (seg.get("text") or "").strip()
        speaker_name, text = _extract_speaker_tag(text_raw)
        t = text.lower()

        if _looks_like_operator(text_raw):
            role = "operator"
            add_participant("operator", speaker_name or "Operator")
            if section == "qa":
                nm = _extract_named_analyst_from_operator(text_raw)
                if nm:
                    add_participant("analysts", nm)

        elif section == "qa":
            if any(r.search(text_raw) for r in ANALYST_RES) or _looks_like_question(text_raw):
                role = "analyst"
                add_participant("analysts", speaker_name)
            else:
                role = "management"
                add_participant("management", speaker_name)

        else:
            role = "management"
            add_participant("management", speaker_name)

        return {
            "start": float(seg.get("start")) if seg.get("start") is not None else None,
            "end": float(seg.get("end")) if seg.get("end") is not None else None,
            "section": section,
            "role": role,
            "speaker": speaker_name,
            "speaker_id": seg.get("speaker_id"),
            "text": text,
        }

    def section_for_index(i: int) -> str:
        if qa_start_idx is not None and i >= qa_start_idx:
            return "qa"
        if prep_start_idx is not None and i >= prep_start_idx:
            return "prepared"
        return "intro"

    for i, seg in enumerate(segments_in):
        sec = section_for_index(i)
        if sec == "intro":
            intro_out.append(classify(seg, "intro"))
        elif sec == "prepared":
            prepared_out.append(classify(seg, "prepared"))
        else:
            qa_out.append(classify(seg, "qa"))

    qa_pairs = _build_qa_pairs(qa_out)
    seg_id = _new_id("seg")

    prepared_start_time = segments_in[prep_start_idx].get("start") if prep_start_idx is not None else None
    qa_start_time = segments_in[qa_start_idx].get("start") if qa_start_idx is not None else None

    out = {
        "segment_id": seg_id,
        "transcript_id": transcript_id,
        "intro": intro_out,
        "prepared": prepared_out,
        "qa": qa_out,
        "qa_pairs": qa_pairs,
        "participants": {
            "management": sorted(participants["management"].values()),
            "analysts": sorted(participants["analysts"].values()),
            "operator": sorted(participants["operator"].values()),
            "unknown": sorted(participants["unknown"].values()),
        },
        "meta": {
            "prepared_start_index": prep_start_idx,
            "prepared_start_time": prepared_start_time,
            "qa_start_index": qa_start_idx,
            "qa_start_time": qa_start_time,
            "method": "heuristic_v2_sections",
        },
    }

    _write_json(TRANSCRIPTS / f"{seg_id}.segments.json", out)
    return out

def _analyze_earnings_call_impl(segment_id: str, ticker: str, quarter: str) -> Dict[str, Any]:
    # Analysis stays heuristic and evidence-first: topic hits, tone scoring,
    # extracted analyst questions, and scored QA pairs are all persisted so the
    # voice agent can answer later without reprocessing.
    path = TRANSCRIPTS / f"{segment_id}.segments.json"
    if not path.exists():
        return {"error": f"Unknown segment_id: {segment_id}"}

    seg = _read_json(path)
    qa_pairs = seg.get("qa_pairs", []) or []
    scored_pairs = []
    for p in qa_pairs[:20]:
        q = (p.get("question") or "").strip()
        a = (p.get("answer") or "").strip()
        if not q:
            continue
        p2 = dict(p)
        p2["answer_quality"] = _answer_quality(q, a)
        scored_pairs.append(p2)

    all_segs = []
    for section_name in ("intro", "prepared", "qa"):
        for s in seg.get(section_name, []) or []:
            all_segs.append(s)

    if not all_segs:
        return {"error": f"Segment file {segment_id} has no segments"}

    mgmt_text = " ".join(s.get("text", "") for s in all_segs if s.get("role") == "management")
    analyst_text = " ".join(s.get("text", "") for s in all_segs if s.get("role") == "analyst")

    management_tone = _simple_tone(mgmt_text) if mgmt_text.strip() else {"label": "unknown", "confidence": 0.0}
    analyst_tone = _simple_tone(analyst_text) if analyst_text.strip() else {"label": "unknown", "confidence": 0.0}

    evidence = []
    topic_rollup: Dict[str, int] = {}

    for s in all_segs:
        text = (s.get("text") or "").strip()
        if not text:
            continue

        hits = _topic_hits(text)
        if hits:
            for k, v in hits.items():
                topic_rollup[k] = topic_rollup.get(k, 0) + v

            evidence.append({
                "section": s.get("section"),
                "role": s.get("role"),
                "speaker": s.get("speaker"),
                "start": s.get("start"),
                "end": s.get("end"),
                "topics": hits,
                "text": text,
            })

    def ev_score(e: dict) -> tuple:
        topic_score = sum(e.get("topics", {}).values())
        sec_bonus = {"prepared": 2, "qa": 1, "intro": 0}.get(e.get("section"), 0)
        return (topic_score + sec_bonus, topic_score, sec_bonus)

    evidence.sort(key=ev_score, reverse=True)
    evidence = evidence[:30]

    questions = []
    for s in (seg.get("qa", []) or []):
        if s.get("role") == "analyst":
            t = (s.get("text") or "").strip()
            if not t:
                continue
            if _looks_like_question(t):
                questions.append({
                    "speaker": s.get("speaker"),
                    "start": s.get("start"),
                    "end": s.get("end"),
                    "text": t,
                })
    questions = questions[:20]

    bullish_signals = []
    bearish_signals = []
    key_concerns = []

    for e in evidence:
        txt = e["text"]
        tone = _simple_tone(txt)
        item = {
            "topics": sorted(e.get("topics", {}).keys()),
            "section": e.get("section"),
            "start": e.get("start"),
            "text": txt,
        }
        if tone["label"] == "positive" and tone["confidence"] >= 0.55:
            bullish_signals.append(item)
        elif tone["label"] == "negative" and tone["confidence"] >= 0.55:
            bearish_signals.append(item)
            key_concerns.append(item)

    analysis_id = _new_id("an")
    analysis = {
        "analysis_id": analysis_id,
        "segment_id": segment_id,
        "ticker": _norm_ticker(ticker),
        "quarter": quarter,
        "management_tone": management_tone,
        "analyst_tone": analyst_tone,
        "topic_rollup": dict(sorted(topic_rollup.items(), key=lambda kv: kv[1], reverse=True)),
        "key_concerns": key_concerns[:10],
        "bullish_signals": bullish_signals[:10],
        "bearish_signals": bearish_signals[:10],
        "questions": questions,
        "evidence": evidence,
        "qa_pairs_scored": scored_pairs,
    }

    _write_json(TRANSCRIPTS / f"{analysis_id}.analysis.json", analysis)
    return analysis

def _render_report_impl(analysis_id: str, format: str = "markdown") -> Dict[str, Any]:
    # Optional human-readable artifact generated from the stored analysis JSON.
    path = TRANSCRIPTS / f"{analysis_id}.analysis.json"
    if not path.exists():
        return {"error": f"Unknown analysis_id: {analysis_id}"}

    analysis = _read_json(path)
    report_id = _new_id("report")

    if format not in ("markdown",):
        return {"error": "MVP supports format='markdown' only"}

    def fmt_time(x):
        if x is None:
            return "?"
        try:
            return f"{float(x):.1f}s"
        except Exception:
            return "?"

    top_topics = list((analysis.get("topic_rollup") or {}).items())[:8]
    questions = analysis.get("questions") or []
    concerns = analysis.get("key_concerns") or []
    bull = analysis.get("bullish_signals") or []
    bear = analysis.get("bearish_signals") or []
    evidence = analysis.get("evidence") or []

    bullets = []
    if top_topics:
        bullets.append("Top themes: " + ", ".join(k for k, _ in top_topics[:5]))
    mt = analysis.get("management_tone", {})
    at = analysis.get("analyst_tone", {})
    if mt.get("label"):
        bullets.append(f"Management tone: **{mt.get('label')}** (conf {mt.get('confidence')})")
    if at.get("label"):
        bullets.append(f"Analyst tone: **{at.get('label')}** (conf {at.get('confidence')})")
    if concerns:
        bullets.append(f"Key risks flagged: {min(len(concerns), 3)}+ negative passages detected")
    if questions:
        bullets.append(f"Analyst Qs captured: {len(questions)}")

    def md_block_items(items, title):
        if not items:
            return f"_{title}: none detected_\n"
        lines = [f"### {title}"]
        for i, it in enumerate(items[:10], 1):
            t = (it.get("text", "") or "").strip().replace("\n", " ")
            lines.append(f"{i}. ({fmt_time(it.get('start'))}) **{', '.join(it.get('topics') or [])}** — {t}")
        return "\n".join(lines) + "\n"

    if questions:
        q_lines = ["## Top analyst questions"]
        for i, q in enumerate(questions[:10], 1):
            t = (q.get("text") or "").strip().replace("\n", " ")
            who = q.get("speaker") or "Analyst"
            q_lines.append(f"{i}. ({fmt_time(q.get('start'))}) **{who}** — {t}")
        q_md = "\n".join(q_lines) + "\n"
    else:
        q_md = "## Top analyst questions\n_None detected_\n"

    ev_lines = ["## Best evidence excerpts"]
    for i, e in enumerate(evidence[:12], 1):
        t = (e.get("text") or "").strip().replace("\n", " ")
        who = e.get("speaker") or e.get("role") or "speaker"
        sec = e.get("section") or "?"
        topics = ", ".join(sorted((e.get("topics") or {}).keys()))
        ev_lines.append(f"{i}. ({sec}, {fmt_time(e.get('start'))}) **{who}** [{topics}] — {t}")
    ev_md = "\n".join(ev_lines) + "\n"

    md = f"""# {analysis.get('ticker')} {analysis.get('quarter')} — Earnings Call Analysis (Heuristics)

## Executive summary
{os.linesep.join(f"- {b}" for b in bullets) if bullets else "- (No summary bullets)"}

## Tone
- Management: {analysis.get('management_tone')}
- Analysts: {analysis.get('analyst_tone')}

## Top topics
{os.linesep.join(f"- {k}: {v}" for k, v in top_topics) if top_topics else "_None detected_"}

{q_md}

{md_block_items(concerns, "Key concerns (negative excerpts)")}

{md_block_items(bull, "Bullish signals (positive excerpts)")}

{md_block_items(bear, "Bearish signals (negative excerpts)")}

{ev_md}
"""

    out_path = REPORTS / f"{report_id}.md"
    out_path.write_text(md, encoding="utf-8")
    return {"report_id": report_id, "format": "markdown", "path": str(out_path)}

def _load_analysis_by_session(session: Dict[str, Any]) -> Dict[str, Any]:
    analysis_id = session.get("analysis_id")
    p = TRANSCRIPTS / f"{analysis_id}.analysis.json"
    if not p.exists():
        return {"error": f"Missing analysis file for analysis_id={analysis_id}"}
    return _read_json(p)

def _load_segments_by_session(session: Dict[str, Any]) -> Dict[str, Any]:
    segment_id = session.get("segment_id")
    p = TRANSCRIPTS / f"{segment_id}.segments.json"
    if not p.exists():
        return {"error": f"Missing segments file for segment_id={segment_id}"}
    return _read_json(p)

def _get_session_summary_impl(session_id: str) -> Dict[str, Any]:
    session = _load_session(session_id)
    if "error" in session:
        return session

    analysis = _load_analysis_by_session(session)
    if "error" in analysis:
        return analysis

    topic_rollup = analysis.get("topic_rollup") or {}
    top_topics = sorted(topic_rollup.items(), key=lambda kv: kv[1], reverse=True)[:8]

    return {
        "session_id": session_id,
        "ticker": session.get("ticker"),
        "quarter": session.get("quarter"),
        "management_tone": analysis.get("management_tone"),
        "analyst_tone": analysis.get("analyst_tone"),
        "top_topics": top_topics,
        "num_questions": len(analysis.get("questions") or []),
        "num_key_concerns": len(analysis.get("key_concerns") or []),
        "num_bullish": len(analysis.get("bullish_signals") or []),
        "num_bearish": len(analysis.get("bearish_signals") or []),
    }

def _search_evidence_impl(
    session_id: str,
    query: str,
    top_k: int = 5,
    role: Optional[str] = None,
    section: Optional[str] = None,
    source: str = "analysis",  # "analysis" or "segments"
) -> Dict[str, Any]:
    # Search works over either curated analysis evidence or the raw segmented
    # transcript pool, using a lightweight token-overlap ranking approach.
    rec = _get_or_build_retrieval_cache(session_id)
    if "error" in rec:
        return rec

    q = (query or "").strip()
    if not q:
        return {"error": "query is empty", "session_id": session_id}

    qk = _keyword_set(q)
    if not qk:
        return {"session_id": session_id, "query": query, "results": []}

    results = []

    if source == "analysis":
        evidence = rec["evidence"]
        inv = rec["ev_inv"]
        kws = rec["ev_kws"]

        # Candidate shortlist via inverted index
        cand = set()
        for w in qk:
            for idx in inv.get(w, []):
                cand.add(idx)

        # If nothing matches (very short query), scan a small head window
        if not cand:
            cand = set(range(min(len(evidence), 250)))

        for i in cand:
            e = evidence[i]
            if role and (e.get("role") != role):
                continue
            if section and (e.get("section") != section):
                continue

            # Score using precomputed tokens
            overlap = len(qk & kws[i])
            if overlap <= 0:
                continue

            text = (e.get("text") or "").strip()
            literal_bonus = 1.0 if any(w in text.lower() for w in qk) else 0.0
            topic_bonus = 0.2 * sum((e.get("topics") or {}).values())
            sc = overlap + literal_bonus + topic_bonus

            results.append({
                "score": sc,
                "section": e.get("section"),
                "role": e.get("role"),
                "speaker": e.get("speaker"),
                "start": e.get("start"),
                "end": e.get("end"),
                "topics": e.get("topics"),
                "text": text,
            })

    else:
        pool = rec["seg_pool"]
        inv = rec["seg_inv"]
        kws = rec["seg_kws"]

        cand = set()
        for w in qk:
            for idx in inv.get(w, []):
                cand.add(idx)

        if not cand:
            cand = set(range(min(len(pool), 350)))

        for i in cand:
            s = pool[i]
            if role and (s.get("role") != role):
                continue
            if section and (s.get("section") != section):
                continue

            overlap = len(qk & kws[i])
            if overlap <= 0:
                continue

            text = (s.get("text") or "").strip()
            topics = _topic_hits(text)  # optional; you can also skip for speed
            literal_bonus = 1.0 if any(w in text.lower() for w in qk) else 0.0
            topic_bonus = 0.2 * sum((topics or {}).values())
            sc = overlap + literal_bonus + topic_bonus

            results.append({
                "score": sc,
                "section": s.get("section"),
                "role": s.get("role"),
                "speaker": s.get("speaker"),
                "start": s.get("start"),
                "end": s.get("end"),
                "topics": topics,
                "text": text,
            })

    results.sort(key=lambda r: r["score"], reverse=True)
    results = results[: max(1, min(int(top_k), 15))]

    return {
        "session_id": session_id,
        "query": query,
        "top_k": top_k,
        "filters": {"role": role, "section": section, "source": source},
        "results": results,
        "meta": {
            "cache_size_sessions": len(_RETRIEVAL_CACHE),
            "candidates_considered": len(results),  # returned results count (not cand size)
        },
    }


def _get_qa_pairs_impl(session_id: str, filter: str = "direct", top_k: int = 5) -> Dict[str, Any]:
    # Supports voice prompts such as "most direct answer" or "most evasive
    # answer" by ranking saved QA pairs with precomputed quality metrics.
    rec = _get_or_build_retrieval_cache(session_id)
    if "error" in rec:
        return rec

    pairs = rec.get("qa_pairs") or []
    if not pairs:
        return {"session_id": session_id, "filter": filter, "pairs": []}

    filt = (filter or "").strip().lower()

    qa_kws = rec.get("qa_kws") or []
    qa_inv = rec.get("qa_inv") or {}

    # Precompute once (avoid doing it per candidate)
    topic = None
    topic_tokens: set[str] | None = None
    if filt.startswith("topic:"):
        topic = filt.split("topic:", 1)[1].strip()
        topic_tokens = _keyword_set(topic)

    def pair_score(p: Dict[str, Any]) -> float:
        aq = p.get("answer_quality") or {}
        directness = float(aq.get("directness", 0.0))
        uncertainty = float(aq.get("uncertainty", 0.0))
        specificity = float(aq.get("specificity", 0.0))
        evasive = bool(aq.get("evasive", False))

        if filt == "evasive":
            return (1.0 if evasive else 0.0) + (1.0 - directness) + 0.1 * uncertainty
        if filt == "direct":
            return directness + 0.1 * specificity - 0.05 * uncertainty

        if topic is not None:
            # Keep your original semantics: topic refers to TOPIC_PATTERNS key
            txt = (p.get("question") or "") + " " + (p.get("answer") or "")
            hits = _topic_hits(txt).get(topic, 0)
            return hits + directness

        return directness

    def shortlist_indices_for_filter() -> set[int]:
        # For topic filters, shortlist candidates by token overlap on the topic string
        if topic_tokens:
            cand = set()
            for w in topic_tokens:
                for idx in qa_inv.get(w, []):
                    cand.add(idx)
            return cand if cand else set(range(min(len(pairs), 250)))

        # For other filters, just consider a head window for speed
        return set(range(min(len(pairs), 400)))

    cand = shortlist_indices_for_filter()

    scored: list[tuple[float, dict]] = []
    for i in cand:
        if i < 0 or i >= len(pairs):
            continue  # safety guard

        p = pairs[i]
        s = pair_score(p)

        # Small bonus for keyword overlap with topic string
        if topic_tokens:
            kws_i = qa_kws[i] if i < len(qa_kws) else set()
            s += 0.25 * len(topic_tokens & kws_i)

        scored.append((s, p))

    scored.sort(key=lambda x: x[0], reverse=True)

    out_pairs = []
    for s, p in scored[: max(1, min(int(top_k), 10))]:
        out_pairs.append({
            "pair_id": p.get("pair_id"),
            "analyst": p.get("analyst"),
            "management": p.get("management"),
            "question": p.get("question"),
            "answer": p.get("answer"),
            "answer_quality": p.get("answer_quality"),
            "start": p.get("start"),
            "end": p.get("end"),
            "score": round(float(s), 3),
        })

    return {"session_id": session_id, "filter": filter, "top_k": top_k, "pairs": out_pairs}



def _list_sessions_impl(limit: int = 20) -> Dict[str, Any]:
    items = []
    for p in sorted(SESSIONS.glob("sess_*.json"), key=lambda x: x.stat().st_mtime, reverse=True)[:limit]:
        rec = _read_json(p)
        items.append({
            "session_id": rec.get("session_id"),
            "ticker": rec.get("ticker"),
            "quarter": rec.get("quarter"),
            "created_at": rec.get("created_at"),
        })
    return {"sessions": items}


def _find_sessions_impl(ticker: str, quarter: str | None = None, limit: int = 50) -> Dict[str, Any]:
    # Session discovery is index-first for speed, then self-heals from a direct
    # scan if the index is stale or incomplete.
    tkr = _norm_ticker(ticker)
    qtr_norm = _norm_quarter(quarter) if quarter else None

    idx = _load_session_index()
    matches: list[dict] = []

    stale_keys: list[str] = []
    changed = False

    # ---- 1) index-first path (and prune bad entries) ----
    for key, sess_id in (idx or {}).items():
        if not isinstance(key, str) or not isinstance(sess_id, str):
            stale_keys.append(key)
            continue

        parts = key.split("|")
        if len(parts) != 3:
            stale_keys.append(key)
            continue

        kt, kq, kalias = parts[0], parts[1], parts[2]

        # Optional: if you want keys to be normalized strictly, treat non-normalized as stale:
        # expected_key = f"{_norm_ticker(kt)}|{_norm_quarter(kq)}|{kalias}"
        # if expected_key != key:
        #     # normalize in-place rather than deleting
        #     idx.pop(key, None)
        #     idx[expected_key] = sess_id
        #     changed = True
        #     kt, kq = _norm_ticker(kt), _norm_quarter(kq)

        if kt != tkr:
            continue
        if qtr_norm and kq != qtr_norm:
            continue

        sess = _load_session(sess_id)
        if "error" in sess:
            stale_keys.append(key)
            continue

        matches.append({
            "session_id": sess.get("session_id"),
            "ticker": sess.get("ticker"),
            "quarter": sess.get("quarter"),
            "quarter_norm": sess.get("quarter_norm"),
            "quarter_sort": sess.get("quarter_sort") or _quarter_sort_key(sess.get("quarter") or ""),
            "media_alias": sess.get("media_alias") or kalias,
            "media_path": sess.get("media_path"),
            "analysis_id": sess.get("analysis_id"),
            "transcript_id": sess.get("transcript_id"),
            "segment_id": sess.get("segment_id"),
            "created_at": sess.get("created_at"),
        })

    # prune after iteration
    if stale_keys:
        for k in stale_keys:
            if k in idx:
                del idx[k]
                changed = True

    if changed:
        _save_session_index(idx)

    matches.sort(
        key=lambda x: (
            tuple(x.get("quarter_sort") or _quarter_sort_key(x.get("quarter") or "")),
            float(x.get("created_at") or 0),
        ),
        reverse=True,
    )
    matches = matches[: max(1, min(int(limit), 100))]

    # ---- 2) fallback scan only if index misses ----
    if matches:
        return {"ticker": tkr, "quarter": quarter, "quarter_norm": qtr_norm, "matches": matches}

    scanned = _scan_sessions_fallback(ticker=tkr, quarter=quarter, limit=limit)

    # ---- 3) self-heal index if fallback found sessions ----
    if scanned:
        changed = False
        for s in scanned:
            alias = (s.get("media_alias") or "").strip()
            if not alias:
                continue

            key = f"{tkr}|{_norm_quarter(s.get('quarter') or '')}|{alias}"
            sid = s.get("session_id")
            if sid and idx.get(key) != sid:
                idx[key] = sid
                changed = True

        if changed:
            _save_session_index(idx)

    return {"ticker": tkr, "quarter": quarter, "quarter_norm": qtr_norm, "matches": scanned}


def _get_latest_session_impl(ticker: str, quarter: str | None = None) -> Dict[str, Any]:
    r = _find_sessions_impl(ticker, quarter, limit=50)
    matches = r.get("matches") or []
    if not matches:
        return {"error": "No session found", "ticker": ticker, "quarter": quarter, "quarter_norm": _norm_quarter(quarter or "")}
    return {"latest": matches[0], "count": len(matches)}


def _list_media_aliases_impl() -> Dict[str, Any]:
    items = []
    for alias, meta in MEDIA_LIBRARY.items():
        items.append({
            "alias": alias,
            "ticker": meta.get("ticker"),
            "quarter": meta.get("quarter"),
            "path": meta.get("path"),
            "company": meta.get("company"),
        })
    return {"media_aliases": items}

def _resolve_media_alias_impl(spoken: str, ticker: str | None = None, quarter: str | None = None) -> Dict[str, Any]:
    s = _norm(spoken)
    tkr = (ticker or "").upper().strip()
    qtr = _norm(quarter or "")

    best = None
    best_score = -1.0
    scored = []

    for alias, meta in MEDIA_LIBRARY.items():
        score = 0.0

        for k in (meta.get("keywords") or []):
            if _norm(k) in s:
                score += 2.0

        if tkr and meta.get("ticker") == tkr:
            score += 3.0
        if qtr and _norm(meta.get("quarter", "")) == qtr:
            score += 2.0

        alias_tokens = set(_norm(alias).split())
        spoken_tokens = set(s.split())
        score += 0.3 * len(alias_tokens & spoken_tokens)

        scored.append({"alias": alias, "score": round(score, 3), "meta": {"ticker": meta.get("ticker"), "quarter": meta.get("quarter")}})

        if score > best_score:
            best_score = score
            best = alias

    scored.sort(key=lambda x: x["score"], reverse=True)

    if best is None or best_score < 2.0:
        return {"error": "No confident match", "spoken": spoken, "candidates": scored[:5]}

    return {"spoken": spoken, "best_alias": best, "score": round(best_score, 3), "candidates": scored[:5]}

def _ingest_earnings_call_impl(
    media_alias: str,
    ticker: str,
    quarter: str,
    render: bool = False,
    report_format: str = "markdown",
) -> Dict[str, Any]:
    # Main offline ingestion path used by both CLI and MCP tools. It skips work
    # when a matching session or identical file hash already exists.
    # Guard 1: session exists for ticker+quarter
    existing = _get_latest_session_impl(ticker, quarter)
    if "latest" in existing:
        return {
            "cached": True,
            "session": existing["latest"],
            "note": "Session already exists; ingestion skipped",
        }

    call_key = _call_key(ticker, quarter, media_alias)
    idx = _load_session_index()
    if call_key in idx:
        sess = _load_session(idx[call_key])
        if "error" not in sess:
            return {"cached": True, "session": sess, "note": "Session index match; ingestion skipped"}

    meta = MEDIA_LIBRARY.get(media_alias)
    if not meta:
        return {"error": f"Unknown media_alias: {media_alias}", "available": list(MEDIA_LIBRARY.keys())}

    local_path = meta.get("path")
    if not local_path:
        return {"error": f"Alias has no path: {media_alias}", "meta": meta}

    p = Path(local_path).expanduser()
    if not p.exists():
        return {"error": f"Media file not found: {str(p)}", "media_alias": media_alias}

    # Guard 2: exact file hash already ingested
    already = _file_already_ingested(p)
    if already:
        return {"cached": True, "session": already, "note": "Exact media file already ingested (hash match); ingestion skipped"}

    media = _register_media_impl(source_type="media", local_path=str(p), ticker=ticker, quarter=quarter)

    audio = _extract_audio_impl(media["media_id"])
    if "error" in audio:
        return {"stage": "extract_audio", "error": audio}

    transcript = _transcribe_impl(audio["audio_id"], diarize=True)
    if "error" in transcript:
        return {"stage": "transcribe", "error": transcript}

    segmented = _segment_earnings_call_impl(transcript["transcript_id"])
    if "error" in segmented:
        return {"stage": "segment", "error": segmented}

    analysis = _analyze_earnings_call_impl(segment_id=segmented["segment_id"], ticker=ticker, quarter=quarter)
    if "error" in analysis:
        return {"stage": "analyze", "error": analysis}

    report = None
    if render:
        report = _render_report_impl(analysis_id=analysis["analysis_id"], format=report_format)

    session = _create_session(
        ticker=ticker,
        quarter=quarter,
        transcript_id=transcript["transcript_id"],
        segment_id=segmented["segment_id"],
        analysis_id=analysis["analysis_id"],
        media_alias=media_alias,
        media_path=str(p),
    )

    idx[call_key] = session["session_id"]
    _save_session_index(idx)

    return {
        "cached": False,
        "session": session,
        "media_alias": media_alias,
        "media_path": str(p),
        "transcript_id": transcript["transcript_id"],
        "segment_id": segmented["segment_id"],
        "analysis_id": analysis["analysis_id"],
        "report": report,
    }

def _ingest_from_spoken_impl(spoken: str, ticker: str, quarter: str, render: bool = False) -> Dict[str, Any]:
    existing = _get_latest_session_impl(ticker, quarter)
    if "latest" in existing:
        return {"cached": True, "session": existing["latest"], "note": "Session already exists; ingestion skipped"}

    r = _resolve_media_alias_impl(spoken, ticker=ticker, quarter=quarter)
    if "error" in r:
        return r
    alias = r["best_alias"]
    return _ingest_earnings_call_impl(alias, ticker, quarter, render)

def _batch_ingest_offline(aliases: list[str] | None = None, render: bool = False) -> dict:
    # Convenience helper for preparing multiple earnings calls before a live
    # Voice Bridge demo.
    targets = aliases or list(MEDIA_LIBRARY.keys())
    results = []
    for a in targets:
        meta = MEDIA_LIBRARY.get(a)
        if not meta:
            results.append({"alias": a, "error": "Unknown media_alias"})
            continue
        results.append(_ingest_earnings_call_impl(
            media_alias=a,
            ticker=meta.get("ticker"),
            quarter=meta.get("quarter"),
            render=render,
            report_format="markdown",
        ))
    return {"count": len(results), "results": results}


# =========================
# Compare: baseline + evidence + optional LLM bullets
# =========================

# Company comparison is grounded in previously ingested sessions. The server
# always returns a deterministic baseline summary, and can optionally ask a
# local Ollama model to turn evidence snippets into polished comparison bullets.

def _gather_compare_evidence(session_id: str, ticker: str, focus: str | None = None, per_company: int = 8) -> list[dict]:
    summ = _get_session_summary_impl(session_id)
    if "error" in summ:
        return []

    topics = [t for t, _ in (summ.get("top_topics") or [])][:4]
    queries = [focus] if focus else topics
    queries = [q for q in queries if q]

    snippets = []
    seen = set()

    for q in queries:
        r = _search_evidence_impl(session_id=session_id, query=q, top_k=3, source="analysis")
        for it in (r.get("results") or []):
            txt = (it.get("text") or "").strip()
            if not txt:
                continue
            key = (round(float(it.get("start") or 0.0), 1), txt[:80])
            if key in seen:
                continue
            seen.add(key)
            snippets.append({
                "ticker": ticker,
                "start": it.get("start"),
                "section": it.get("section"),
                "role": it.get("role"),
                "topics": sorted((it.get("topics") or {}).keys()),
                "text": txt,
            })
            if len(snippets) >= per_company:
                return snippets

    return snippets

def _ollama_generate_compare_bullets(bundle: dict) -> dict:
    """
    Returns dict that SHOULD be JSON with:
    { "bullets": [ { "title":..., "insight":..., "tickers":[...], "citations":[...] }, ... ] }
    """
    system = (
        "You are an earnings-call comparison analyst.\n"
        "CRITICAL RULES:\n"
        "- Use ONLY the provided evidence snippets.\n"
        "- Do NOT use outside knowledge.\n"
        "- Every bullet MUST cite at least 1 snippet_id from the provided bundle.\n"
        "- Return ONLY valid JSON matching the schema.\n"
        "- Exactly 5 bullets if possible; if insufficient evidence, return fewer bullets (still valid JSON).\n"
    )

    prompt = (
        "Return ONLY JSON with this schema:\n"
        "{\n"
        '  "bullets": [\n'
        "    {\n"
        '      "title": "short title",\n'
        '      "insight": "1-2 sentence insight grounded in citations",\n'
        '      "tickers": ["AAA","BBB"],\n'
        '      "citations": ["AAA_01","BBB_03"]\n'
        "    }\n"
        "  ]\n"
        "}\n\n"
        "EVIDENCE_BUNDLE_JSON:\n"
        + json.dumps(bundle, ensure_ascii=False)
    )

    # Use the larger compare model because this prompt consolidates evidence
    # across multiple companies and citations.
    resp = ollama_generate(
        model=MODEL_COMPARE,
        system=system,
        prompt=prompt,
        temperature=0.2,
        num_predict=600,
        timeout_sec=180,
    )
    text = (resp.get("response") or "").strip()

    try:
        out = json.loads(text)
        if isinstance(out, dict):
            return out
        return {"error": "ollama_non_dict", "raw": text[:1200]}
    except Exception as e:
        return {"error": "ollama_json_parse_failed", "detail": str(e), "raw": text[:1200]}

def _validate_bullets(llm_out: dict, valid_ids: set[str]) -> list[dict]:
    bullets = llm_out.get("bullets") if isinstance(llm_out, dict) else None
    if not isinstance(bullets, list):
        return []

    clean = []
    for b in bullets:
        if not isinstance(b, dict):
            continue
        cits = b.get("citations")
        if not isinstance(cits, list) or not cits:
            continue
        cits = [c for c in cits if c in valid_ids]
        if not cits:
            continue
        clean.append({
            "title": (b.get("title") or "").strip(),
            "insight": (b.get("insight") or "").strip(),
            "tickers": b.get("tickers") or [],
            "citations": cits
        })
    return clean[:5]

def _compare_companies_impl(
    tickers: list[str],
    quarter: str,
    focus: str | None = None,
    use_llm: bool = False,
) -> dict:
    # This tool is intentionally strict: it compares only the requested quarter
    # and returns an explicit missing-ingestion error instead of improvising.
    tickers = [_norm_ticker(t) for t in (tickers or []) if t]
    # keep voice demo tight
    tickers = tickers[:3]

    if len(tickers) < 2:
        return {"error": "Need at least two tickers"}

    # Resolve sessions for ticker+quarter (grounded)
    sessions: Dict[str, Any] = {}
    missing: List[str] = []
    for t in tickers:
        r = _get_latest_session_impl(t, quarter)
        if "latest" in r:
            sessions[t] = r["latest"]
        else:
            missing.append(t)

    if missing:
        # This is the behavior you wanted: grounded + explicit missing ingestion
        return {
            "error": "Missing sessions",
            "missing": missing,
            "quarter": quarter,
            "message": f"I don’t have {', '.join(missing)} ingested for that quarter yet."
        }

    # Gather summaries + evidence snippets
    bundle: Dict[str, Any] = {
        "quarter": quarter,
        "focus": focus,
        "companies": [],
    }
    snippet_map: Dict[str, Dict[str, Any]] = {}  # snippet_id -> snippet

    for t, s in sessions.items():
        sid = s["session_id"]
        summ = _get_session_summary_impl(sid)
        evidence = _gather_compare_evidence(sid, t, focus=focus, per_company=8)

        ev_out = []
        for i, e in enumerate(evidence, 1):
            sn_id = f"{t}_{i:02d}"
            snippet = {**e, "snippet_id": sn_id, "session_id": sid}
            snippet_map[sn_id] = snippet
            ev_out.append(snippet)

        bundle["companies"].append({
            "ticker": t,
            "session_id": sid,
            "summary": summ,
            "snippets": ev_out,
        })

    # Deterministic baseline (always returned)
    baseline = []
    for c in bundle["companies"]:
        summ = c["summary"] if isinstance(c.get("summary"), dict) else {}
        baseline.append({
            "ticker": c.get("ticker"),
            "management_tone": summ.get("management_tone"),
            "analyst_tone": summ.get("analyst_tone"),
            "top_topics": (summ.get("top_topics") or [])[:5],
            "num_questions": summ.get("num_questions"),
        })

    out: Dict[str, Any] = {
        "quarter": quarter,
        "focus": focus,
        "sessions": sessions,
        "baseline": baseline,
        "evidence": list(snippet_map.values()),  # for UI / debugging
        "llm": {"enabled": bool(use_llm), "bullets": []},
    }

    if not use_llm:
        return out

    valid_ids = set(snippet_map.keys())
    llm_payload = {
        "quarter": quarter,
        "focus": focus,
        "snippets": [
            {
                "snippet_id": k,
                "ticker": v["ticker"],
                "start": v.get("start"),
                "text": v.get("text"),
                "topics": v.get("topics"),
            }
            for k, v in snippet_map.items()
        ],
    }

    llm_out = _ollama_generate_compare_bullets(llm_payload)
    bullets = _validate_bullets(llm_out, valid_ids)

    out["llm"]["raw_error"] = llm_out if "error" in llm_out else None
    out["llm"]["bullets"] = bullets
    out["llm"]["note"] = "Bullets without valid citations are dropped"
    return out

def _get_time_excerpt_impl(
    session_id: str,
    start_sec: float,
    end_sec: float,
    include_audio: bool = True
) -> Dict[str, Any]:
    """
    Return transcript text and, optionally, an mp3 clip for a requested time
    window. The clip length is capped to keep live voice demos responsive.
    """
    MAX_CLIP_SEC = 120.0
    PAD_SEC = 0.25  # audio-only padding; keep transcript window as requested/clamped

    seg_json = _segments_for_session(session_id)
    if "error" in seg_json:
        return seg_json

    mp = _media_path_for_session(session_id)
    if "error" in mp:
        return mp
    media_path: Path = mp["path"]

    # ---- validate + clamp time window ----
    start_sec = float(start_sec)
    end_sec = float(end_sec)

    if end_sec <= start_sec:
        return {
            "error": "end_sec must be > start_sec",
            "session_id": session_id,
            "start_sec": start_sec,
            "end_sec": end_sec,
        }

    requested_end_sec = end_sec
    clamped = False
    if (end_sec - start_sec) > MAX_CLIP_SEC:
        end_sec = start_sec + MAX_CLIP_SEC
        clamped = True

    # ---- collect transcript segments (based on transcript window, not padded window) ----
    segs = _collect_segments_in_window(seg_json, start_sec, end_sec)
    text = " ".join(
        (s.get("text") or "").strip()
        for s in segs
        if (s.get("text") or "").strip()
    ).strip()

    out: Dict[str, Any] = {
        "session_id": session_id,
        "start_sec": start_sec,
        "end_sec": end_sec,
        "requested_end_sec": requested_end_sec,
        "clamped_to_max_sec": clamped,
        "max_clip_sec": MAX_CLIP_SEC,
        "num_segments": len(segs),
        "transcript_text": text if text else None,
        "segments": [
            {
                "start": s.get("start"),
                "end": s.get("end"),
                "section": s.get("section"),
                "role": s.get("role"),
                "speaker": s.get("speaker"),
                "text": s.get("text"),
            }
            for s in segs[:200]  # cap for safety
        ],
        "audio_clip": None,
    }

    # ---- optional audio clip ----
    if include_audio:
        # Ensure excerpts dir exists (do this once at startup too if you prefer)
        try:
            EXCERPTS.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            return {
                "error": "Failed to create EXCERPTS directory",
                "detail": str(e),
                "session_id": session_id,
            }

        clip_start = max(0.0, start_sec - PAD_SEC)
        clip_end = end_sec + PAD_SEC

        clip_id = _new_id("clip")
        out_path = EXCERPTS / (
            f"{clip_id}_{_safe_filename(media_path.stem)}_{start_sec:.1f}-{end_sec:.1f}.mp3"
        )

        try:
            _ffmpeg_clip(media_path, clip_start, clip_end, out_path)
        except Exception as e:
            return {
                "error": "Failed to generate audio clip",
                "detail": str(e),
                "session_id": session_id,
                "start_sec": start_sec,
                "end_sec": end_sec,
            }

        out["audio_clip"] = {
            "clip_id": clip_id,
            "path": str(out_path),
            "clip_start_sec": clip_start,
            "clip_end_sec": clip_end,
            "pad_sec": PAD_SEC,
        }

    return out
    
def _get_speaker_excerpts_impl(
    session_id: str,
    speaker_query: str,
    gap_sec: float = 2.0,
    max_clips: int = 6,
    include_audio: bool = True,
) -> Dict[str, Any]:
    # Used when the voice agent wants "what did the CFO say?" style playback.
    # It groups nearby turns by the same speaker and can attach audio clips.
    if not (session_id or "").startswith("sess_"):
        return {"error": f"Invalid session_id: {session_id}. session_id must start with 'sess_'."}
    MAX_CLIP_SEC = 120.0  # safety cap for demo (2 minutes)

    seg_json = _segments_for_session(session_id)
    if "error" in seg_json:
        return seg_json

    if not _speaker_tags_exist(seg_json):
        # Soft-fail: return empty result instead of error so the agent can fallback
        return {
            "session_id": session_id,
            "speaker_query": speaker_query,
            "matches": 0,
            "merged_chunks": 0,
            "gap_sec": gap_sec,
            "chunks": [],
            "note": "No speaker tags exist; use search_evidence(source='segments') + get_time_excerpt fallback.",
        }

    mp = _media_path_for_session(session_id)
    if "error" in mp:
        return mp
    media_path: Path = mp["path"]

    segs = _collect_segments_by_speaker(seg_json, speaker_query)
    if not segs:
        return {
            "session_id": session_id,
            "speaker_query": speaker_query,
            "matches": 0,
            "merged_chunks": 0,
            "gap_sec": gap_sec,
            "chunks": [],
            "note": "No segments matched speaker_query; try fallback: search_evidence(source='segments') + get_time_excerpt.",
        }

    merged = _merge_segments_timewise(segs, gap_sec=gap_sec)
    merged = merged[: max(1, min(int(max_clips), 20))]

    # Ensure excerpts directory exists (unless you already do it at startup)
    try:
        EXCERPTS.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        return {
            "error": "Failed to create EXCERPTS directory",
            "detail": str(e),
            "session_id": session_id,
        }

    chunks_out = []
    for i, ch in enumerate(merged, 1):
        start_sec = float(ch.get("start") or 0.0)
        end_sec = float(ch.get("end") or start_sec)

        clamped = False
        if (end_sec - start_sec) > MAX_CLIP_SEC:
            end_sec = start_sec + MAX_CLIP_SEC
            clamped = True

        # Optional: keep transcript aligned to clamped audio window
        # (recommended for demo correctness)
        segs_in_window = []
        for s in (ch.get("segments") or []):
            st = s.get("start")
            en = s.get("end")
            if st is None or en is None:
                continue
            if _overlaps(float(st), float(en), start_sec, end_sec):
                segs_in_window.append(s)

        txt = " ".join(
            (s.get("text") or "").strip()
            for s in segs_in_window
            if (s.get("text") or "").strip()
        ).strip()

        item = {
            "chunk_index": i,
            "speaker": ch.get("speaker"),
            "start_sec": start_sec,
            "end_sec": end_sec,
            "clamped_to_max_sec": clamped,
            "max_clip_sec": MAX_CLIP_SEC,
            "text": txt if txt else None,
            "num_segments": len(segs_in_window),
            "audio_clip": None,
        }

        if include_audio:
            clip_id = _new_id("spkclip")
            out_path = EXCERPTS / (
                f"{clip_id}_{_safe_filename(speaker_query)}_{start_sec:.1f}-{end_sec:.1f}.mp3"
            )
            try:
                _ffmpeg_clip(media_path, start_sec, end_sec, out_path)
                item["audio_clip"] = {"clip_id": clip_id, "path": str(out_path)}
            except Exception as e:
                item["audio_clip"] = None
                item["audio_error"] = str(e)

        chunks_out.append(item)

    return {
        "session_id": session_id,
        "speaker_query": speaker_query,
        "matches": len(segs),
        "merged_chunks": len(chunks_out),
        "gap_sec": gap_sec,
        "chunks": chunks_out,
        "note": "Chunks are merged when gap between turns is small; each chunk can have its own audio clip.",
    }


def _highlights_from_spoken_impl(spoken: str) -> Dict[str, Any]:
    """
    Voice-friendly summary helper:
    - resolve ticker from the utterance
    - pick the latest available session
    - return a grounded summary with a few evidence snippets
    """
    r = _resolve_ticker_from_spoken_impl(spoken)
    if "error" in r:
        return r

    tkr = r["ticker"]

    latest = _get_latest_session_impl(tkr, quarter=None)
    if "latest" not in latest:
        return {
            "error": "No sessions found for ticker",
            "ticker": tkr,
            "note": "Ingest the earnings call first.",
        }

    picked = latest["latest"]
    sid = picked["session_id"]

    summ = _get_session_summary_impl(sid)
    if "error" in summ:
        return summ

    # Optional: include a few “best evidence” snippets for the voice agent to read
    # This is fast and LLM-free.
    ev = _search_evidence_impl(session_id=sid, query="guidance", top_k=3, source="analysis")
    snippets = ev.get("results") if isinstance(ev, dict) else []

    return {
        "spoken": spoken,
        "resolved": r,
        "picked_session": picked,
        "summary": summ,
        "highlights": {
            "top_topics": summ.get("top_topics"),
            "management_tone": summ.get("management_tone"),
            "analyst_tone": summ.get("analyst_tone"),
            "num_questions": summ.get("num_questions"),
            "example_evidence": snippets[:3],
        },
    }



# =========================
# MCP Tools
# =========================

# These wrappers expose the underlying helpers to Vocal Bridge. Each wrapper is
# instrumented with timing + structured logging so tool behavior is inspectable.

@mcp.tool
def register_media(
    source_type: str,
    local_path: Optional[str] = None,
    ticker: Optional[str] = None,
    quarter: Optional[str] = None,
    notes: Optional[str] = None,
) -> Dict[str, Any]:
    t0 = time.time()
    status = "ok"
    err = None
    try:
        out = _register_media_impl(source_type, local_path, ticker, quarter, notes)
        status = _status_from_output(out)
        return out
    except Exception as e:
        status = "exception"
        err = repr(e)
        raise
    finally:
        log_tool_event(
            tool="register_media",
            status=status,
            elapsed_ms=(time.time() - t0) * 1000,
            meta={"source_type": source_type, "local_path": local_path, "ticker": ticker, "quarter": quarter},
            err=err,
        )

@mcp.tool
def extract_audio(media_id: str) -> Dict[str, Any]:
    t0 = time.time()
    status = "ok"
    err = None
    try:
        out = _extract_audio_impl(media_id)
        status = _status_from_output(out)
        return out
    except Exception as e:
        status = "exception"
        err = repr(e)
        raise
    finally:
        log_tool_event(
            tool="extract_audio",
            status=status,
            elapsed_ms=(time.time() - t0) * 1000,
            meta={"media_id": media_id},
            err=err,
        )

@mcp.tool
def transcribe(audio_id: str, diarize: bool = True) -> Dict[str, Any]:
    t0 = time.time()
    status = "ok"
    err = None
    try:
        out = _transcribe_impl(audio_id, diarize)
        status = _status_from_output(out)
        return out
    except Exception as e:
        status = "exception"
        err = repr(e)
        raise
    finally:
        log_tool_event(
            tool="transcribe",
            status=status,
            elapsed_ms=(time.time() - t0) * 1000,
            meta={"audio_id": audio_id, "diarize": diarize},
            err=err,
        )

@mcp.tool
def segment_earnings_call(transcript_id: str) -> Dict[str, Any]:
    t0 = time.time()
    status = "ok"
    err = None
    try:
        out = _segment_earnings_call_impl(transcript_id)
        status = _status_from_output(out)
        return out
    except Exception as e:
        status = "exception"
        err = repr(e)
        raise
    finally:
        log_tool_event(
            tool="segment_earnings_call",
            status=status,
            elapsed_ms=(time.time() - t0) * 1000,
            meta={"transcript_id": transcript_id},
            err=err,
        )

@mcp.tool
def analyze_earnings_call(segment_id: str, ticker: str, quarter: str) -> Dict[str, Any]:
    t0 = time.time()
    status = "ok"
    err = None
    try:
        out = _analyze_earnings_call_impl(segment_id, ticker, quarter)
        status = _status_from_output(out)
        return out
    except Exception as e:
        status = "exception"
        err = repr(e)
        raise
    finally:
        log_tool_event(
            tool="analyze_earnings_call",
            status=status,
            elapsed_ms=(time.time() - t0) * 1000,
            meta={"segment_id": segment_id, "ticker": ticker, "quarter": quarter},
            err=err,
        )

@mcp.tool
def render_report(analysis_id: str, format: str = "markdown") -> Dict[str, Any]:
    t0 = time.time()
    status = "ok"
    err = None
    try:
        out = _render_report_impl(analysis_id, format)
        status = _status_from_output(out)
        return out
    except Exception as e:
        status = "exception"
        err = repr(e)
        raise
    finally:
        log_tool_event(
            tool="render_report",
            status=status,
            elapsed_ms=(time.time() - t0) * 1000,
            meta={"analysis_id": analysis_id, "format": format},
            err=err,
        )

@mcp.tool
def get_session_summary(session_id: str) -> Dict[str, Any]:
    t0 = time.time()
    status = "ok"
    err = None
    try:
        out = _get_session_summary_impl(session_id)
        status = _status_from_output(out)
        return out
    except Exception as e:
        status = "exception"
        err = repr(e)
        raise
    finally:
        log_tool_event(
            tool="get_session_summary",
            status=status,
            elapsed_ms=(time.time() - t0) * 1000,
            meta={"session_id": session_id},
            err=err,
        )

@mcp.tool
def get_qa_pairs(session_id: str, filter: str = "direct", top_k: int = 5) -> Dict[str, Any]:
    t0 = time.time()
    status = "ok"
    err = None
    try:
        out = _get_qa_pairs_impl(session_id, filter, top_k)
        status = _status_from_output(out)
        return out
    except Exception as e:
        status = "exception"
        err = repr(e)
        raise
    finally:
        log_tool_event(
            tool="get_qa_pairs",
            status=status,
            elapsed_ms=(time.time() - t0) * 1000,
            meta={"session_id": session_id, "filter": filter, "top_k": top_k},
            err=err,
        )

@mcp.tool
def list_sessions(limit: int = 20) -> Dict[str, Any]:
    t0 = time.time()
    status = "ok"
    err = None
    try:
        out = _list_sessions_impl(limit)
        status = _status_from_output(out)
        return out
    except Exception as e:
        status = "exception"
        err = repr(e)
        raise
    finally:
        log_tool_event(
            tool="list_sessions",
            status=status,
            elapsed_ms=(time.time() - t0) * 1000,
            meta={"limit": limit},
            err=err,
        )

@mcp.tool
def search_evidence(
    session_id: str,
    query: str,
    top_k: int = 5,
    role: Optional[str] = None,
    section: Optional[str] = None,
    source: str = "analysis",
) -> Dict[str, Any]:
    t0 = time.time()
    status = "ok"
    err = None
    try:
        out = _search_evidence_impl(session_id, query, top_k, role, section, source)
        status = _status_from_output(out)
        return out
    except Exception as e:
        status = "exception"
        err = repr(e)
        raise
    finally:
        log_tool_event(
            tool="search_evidence",
            status=status,
            elapsed_ms=(time.time() - t0) * 1000,
            meta={"session_id": session_id, "query": query, "top_k": top_k, "role": role, "section": section, "source": source},
            err=err,
        )

@mcp.tool
def list_media_aliases() -> Dict[str, Any]:
    t0 = time.time()
    status = "ok"
    err = None
    try:
        out = _list_media_aliases_impl()
        status = _status_from_output(out)
        return out
    except Exception as e:
        status = "exception"
        err = repr(e)
        raise
    finally:
        log_tool_event(
            tool="list_media_aliases",
            status=status,
            elapsed_ms=(time.time() - t0) * 1000,
            meta={"count": len(MEDIA_LIBRARY)},
            err=err,
        )
        
        




@mcp.tool
def ingest_earnings_call(
    media_alias: str,
    ticker: str,
    quarter: str,
    render: bool = False,
    report_format: str = "markdown",
) -> Dict[str, Any]:
    t0 = time.time()
    status = "ok"
    err = None
    try:
        out = _ingest_earnings_call_impl(media_alias, ticker, quarter, render, report_format)
        status = _status_from_output(out)
        return out
    except Exception as e:
        status = "exception"
        err = repr(e)
        raise
    finally:
        log_tool_event(
            tool="ingest_earnings_call",
            status=status,
            elapsed_ms=(time.time() - t0) * 1000,
            meta={"media_alias": media_alias, "ticker": ticker, "quarter": quarter, "render": render, "report_format": report_format},
            err=err,
        )

@mcp.tool
def resolve_media_alias(spoken: str, ticker: str | None = None, quarter: str | None = None) -> Dict[str, Any]:
    t0 = time.time()
    status = "ok"
    err = None
    try:
        out = _resolve_media_alias_impl(spoken, ticker, quarter)
        status = _status_from_output(out)
        return out
    except Exception as e:
        status = "exception"
        err = repr(e)
        raise
    finally:
        log_tool_event(
            tool="resolve_media_alias",
            status=status,
            elapsed_ms=(time.time() - t0) * 1000,
            meta={"spoken": spoken, "ticker": ticker, "quarter": quarter},
            err=err,
        )

@mcp.tool
def ingest_from_spoken(spoken: str, ticker: str, quarter: str, render: bool = False) -> Dict[str, Any]:
    t0 = time.time()
    status = "ok"
    err = None
    try:
        out = _ingest_from_spoken_impl(spoken, ticker, quarter, render)
        status = _status_from_output(out)
        return out
    except Exception as e:
        status = "exception"
        err = repr(e)
        raise
    finally:
        log_tool_event(
            tool="ingest_from_spoken",
            status=status,
            elapsed_ms=(time.time() - t0) * 1000,
            meta={"spoken": spoken, "ticker": ticker, "quarter": quarter, "render": render},
            err=err,
        )

@mcp.tool
def find_sessions(ticker: str, quarter: str | None = None, limit: int = 50) -> Dict[str, Any]:
    t0 = time.time()
    status = "ok"
    err = None
    try:
        out = _find_sessions_impl(ticker, quarter, limit)
        status = _status_from_output(out)
        return out
    except Exception as e:
        status = "exception"
        err = repr(e)
        raise
    finally:
        log_tool_event(
            tool="find_sessions",
            status=status,
            elapsed_ms=(time.time() - t0) * 1000,
            meta={"ticker": ticker, "quarter": quarter, "limit": limit},
            err=err,
        )

@mcp.tool
def get_latest_session(ticker: str, quarter: str | None = None) -> Dict[str, Any]:
    t0 = time.time()
    status = "ok"
    err = None
    try:
        out = _get_latest_session_impl(ticker, quarter)
        status = _status_from_output(out)
        return out
    except Exception as e:
        status = "exception"
        err = repr(e)
        raise
    finally:
        log_tool_event(
            tool="get_latest_session",
            status=status,
            elapsed_ms=(time.time() - t0) * 1000,
            meta={"ticker": ticker, "quarter": quarter},
            err=err,
        )

@mcp.tool
def compare_companies(
    tickers: list[str],
    quarter: str,
    focus: str | None = None,
    use_llm: bool = False,
) -> Dict[str, Any]:
    t0 = time.time()
    status = "ok"
    err = None
    try:
        out = _compare_companies_impl(tickers, quarter, focus=focus, use_llm=use_llm)
        status = _status_from_output(out)
        return out
    except Exception as e:
        status = "exception"
        err = repr(e)
        raise
    finally:
        log_tool_event(
            tool="compare_companies",
            status=status,
            elapsed_ms=(time.time() - t0) * 1000,
            meta={"tickers": tickers, "quarter": quarter, "focus": focus, "use_llm": use_llm},
            err=err,
        )

@mcp.tool
def get_time_excerpt(session_id: str, start_sec: float, end_sec: float, include_audio: bool = False) -> Dict[str, Any]:
    t0 = time.time()
    status = "ok"
    err = None
    try:
        out = _get_time_excerpt_impl(session_id, start_sec, end_sec, include_audio=include_audio)
        status = _status_from_output(out)
        return out
    except Exception as e:
        status = "exception"
        err = repr(e)
        raise
    finally:
        log_tool_event(
            tool="get_time_excerpt",
            status=status,
            elapsed_ms=(time.time() - t0) * 1000,
            meta={"session_id": session_id, "start_sec": start_sec, "end_sec": end_sec, "include_audio": include_audio},
            err=err,
        )

@mcp.tool
def get_speaker_excerpts(
    session_id: str,
    speaker_query: str,
    gap_sec: float = 2.0,
    max_clips: int = 6,
    include_audio: bool = False
) -> Dict[str, Any]:
    t0 = time.time()
    status = "ok"
    err = None
    try:
        # Hard guard: never accept non-session IDs (prevents UUID mistakes)
        if not (session_id or "").startswith("sess_"):
            out = {"error": f"Invalid session_id: {session_id}. session_id must start with 'sess_'."}
            status = _status_from_output(out)
            return out

        out = _get_speaker_excerpts_impl(
            session_id=session_id,
            speaker_query=speaker_query,
            gap_sec=gap_sec,
            max_clips=max_clips,
            include_audio=include_audio,
        )
        status = _status_from_output(out)
        return out
    except Exception as e:
        status = "exception"
        err = repr(e)
        raise
    finally:
        log_tool_event(
            tool="get_speaker_excerpts",
            status=status,
            elapsed_ms=(time.time() - t0) * 1000,
            meta={
                "session_id": session_id,
                "speaker_query": speaker_query,
                "gap_sec": gap_sec,
                "max_clips": max_clips,
                "include_audio": include_audio
            },
            err=err,
        )

@mcp.tool
def resolve_ticker_from_spoken(spoken: str) -> Dict[str, Any]:
    t0 = time.time()
    status = "ok"
    err = None
    try:
        out = _resolve_ticker_from_spoken_impl(spoken)
        status = _status_from_output(out)
        return out
    except Exception as e:
        status = "exception"
        err = repr(e)
        raise
    finally:
        log_tool_event(
            tool="resolve_ticker_from_spoken",
            status=status,
            elapsed_ms=(time.time() - t0) * 1000,
            meta={"spoken": spoken},
            err=err,
        )


@mcp.tool
def highlights_from_spoken(spoken: str) -> Dict[str, Any]:
    t0 = time.time()
    status = "ok"
    err = None
    try:
        out = _highlights_from_spoken_impl(spoken)
        status = _status_from_output(out)
        return out
    except Exception as e:
        status = "exception"
        err = repr(e)
        raise
    finally:
        log_tool_event(
            tool="highlights_from_spoken",
            status=status,
            elapsed_ms=(time.time() - t0) * 1000,
            meta={"spoken": spoken},
            err=err,
        )
        
        
@mcp.tool
def warm_session_cache(session_id: str) -> Dict[str, Any]:
    # Pre-build retrieval state for a session before a live demo conversation.
    t0 = time.time()
    rec = _get_or_build_retrieval_cache(session_id)
    if "error" in rec:
        return rec
    return {
        "session_id": session_id,
        "ok": True,
        "cache_sessions": len(_RETRIEVAL_CACHE),
        "elapsed_ms": round((time.time() - t0) * 1000, 1),
    }



# =========================
# Test API (optional, for voice bridge testing)
# =========================

# These HTTP endpoints provide a lightweight way to test ingestion/comparison
# flows outside the MCP client.

test_app = FastAPI()

test_app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@test_app.get("/test/warmup")
def test_warmup():
    return warmup_models()

@test_app.get("/test/list_media_aliases")
def test_list_media_aliases():
    return _list_media_aliases_impl()

@test_app.post("/test/ingest_alias")
def test_ingest_alias(media_alias: str, render: bool = False):
    meta = MEDIA_LIBRARY.get(media_alias)
    if not meta:
        return {"error": "unknown alias", "alias": media_alias}
    return _ingest_earnings_call_impl(
        media_alias=media_alias,
        ticker=meta.get("ticker"),
        quarter=meta.get("quarter"),
        render=render,
        report_format="markdown",
    )

@test_app.post("/test/compare_companies")
def test_compare_companies(tickers: list[str], quarter: str, focus: str | None = None, use_llm: bool = False):
    return _compare_companies_impl(tickers, quarter, focus=focus, use_llm=use_llm)




# =========================
# Entrypoint
# =========================

def run_mcp():
    # MCP endpoint consumed by Vocal Bridge.
    mcp.run(
        transport="http",
        host="127.0.0.1",
        port=9000,
        path="/mcp",
    )

def run_test_api():
    # Small REST test surface that runs alongside MCP for quick validation.
    uvicorn.run(
        test_app,
        host="127.0.0.1",
        port=9001,
    )

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--offline_ingest", action="store_true", help="Run offline ingestion and exit")
    ap.add_argument("--alias", action="append", help="Media alias to ingest (repeatable). If omitted, ingests all.")
    ap.add_argument("--render", action="store_true", help="Also render report during offline ingest")
    args = ap.parse_args()

    if args.offline_ingest:
        out = _batch_ingest_offline(aliases=args.alias, render=args.render)
        print(json.dumps(out, indent=2))
        raise SystemExit(0)

    threading.Thread(target=run_mcp, daemon=True).start()
    run_test_api()
