"""FastAPI HTTP server exposing GET /health and POST /decide."""

from __future__ import annotations

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.compiler import prewarm_rules_if_needed
from app.session import SessionManager
from app.validator import (
    ValidationError,
    parse_json_object,
    validate_event_envelope_and_fields,
)

load_dotenv()

app = FastAPI(title="Night Watch Rule Engine", version="1.0.0")
session_manager = SessionManager()


@app.get("/health")
async def health() -> JSONResponse:
    return JSONResponse(status_code=200, content={"status": "ok"})


@app.post("/decide")
async def decide(request: Request) -> JSONResponse:
    raw_body = await request.body()
    try:
        payload = parse_json_object(raw_body)
        session_id_raw = payload.get("session_id")
        existing_session = (
            session_manager.get_session(session_id_raw)
            if isinstance(session_id_raw, str) and session_id_raw != ""
            else None
        )
        session_id, seq, event_type, ts_dt = validate_event_envelope_and_fields(
            payload,
            session_exists=existing_session is not None,
            known_accounts=existing_session.known_accounts if existing_session is not None else None,
        )
        if event_type == "SESSION_START":
            await prewarm_rules_if_needed(payload["config"]["rules"])
            session = await session_manager.get_or_create_session(session_id, payload)
        else:
            if event_type == "RULES_UPDATE":
                await prewarm_rules_if_needed(payload["rules"])
            session = session_manager.get_session(session_id)
            if session is None:
                raise ValidationError(400, "UNKNOWN_SESSION")

        status, body = await session.handle_event(seq, event_type, ts_dt, payload)
        return JSONResponse(status_code=status, content=body)
    except ValidationError as err:
        return JSONResponse(status_code=err.status, content={"error": err.code})
