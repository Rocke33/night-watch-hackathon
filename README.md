# Night Watch — Real-Time Fraud Rule Engine

Byte City AI Hackathon (RUET CSE Fest 2K27) — Mission 01 solution built with **Python 3.11 + FastAPI + Uvicorn**.

## Architecture

- [`app/main.py`](app/main.py): FastAPI service exposing `GET /health` and `POST /decide`.
- [`app/validator.py`](app/validator.py): Strict JSON parsing and schema validation (`400` error codes).
- [`app/session.py`](app/session.py): Isolated per-`session_id` async state coordinator with `asyncio.Condition` out-of-order sequencing (`gap_timeout_ms`), rush-hour serialization, idempotency (`PAYLOAD_MISMATCH` / `STALE_SEQ`), 7-step decision pipeline, Dhaka-hour `HOLD` capacity, `ANALYST_VERDICT`, and `FREEZE`.
- [`app/compiler.py`](app/compiler.py): Deterministic Rule Language §1.7 + §2 English-to-Rule AST compiler with optional Gemini API fallback (`GEMINI_API_KEY`) and per-rule caching.
- [`app/engine.py`](app/engine.py): Strict JSON-typed rule evaluator (`bool` != `int`, Unicode NFC `contains_any`, `priority` + code-point `id` ordering, enabled-only `facts` output).
- [`app/features.py`](app/features.py): All 8 built-in facts and all Section 2 `f.*` history features.

## Run Locally

```bash
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
```

Optional: set `GEMINI_API_KEY` in `.env` (or environment) to enable Gemini fallback for novel rule phrasings. Without it, the deterministic compiler runs offline with zero external latency.

## Run Tests

```bash
python -m pytest -v
```

## Deploy (Public HTTPS Base URL)

Use the included [`Dockerfile`](Dockerfile) or [`render.yaml`](render.yaml) on Render, Railway, Fly.io, or Google Cloud Run.
**Important:** Keep `--workers 1` so all concurrent async requests for a `session_id` share the in-memory `SessionManager` state.
