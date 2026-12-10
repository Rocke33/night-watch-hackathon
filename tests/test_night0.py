"""End-to-end replay test for Night_Watch_Night_0.json including out-of-order wave."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from app.main import app


@pytest.mark.anyio
async def test_night_0_replay_with_ooo_wave() -> None:
    fixture_path = Path(__file__).parent / "fixtures" / "Night_Watch_Night_0.json"
    night = json.loads(fixture_path.read_text(encoding="utf-8"))
    deliveries = night["deliveries"]

    # Map seq -> delivery for easy concurrent wave dispatch
    by_seq = {d["event"]["seq"]: d for d in deliveries}

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Health check
        h = await client.get("/health")
        assert h.status_code == 200
        assert h.json() == {"status": "ok"}

        # seq 1: SESSION_START
        for seq in (1, 2):
            d = by_seq[seq]
            r = await client.post("/decide", json=d["event"])
            assert r.status_code == d["status"]
            assert r.json() == d["body"]

        # OOO wave: send seq 4 FIRST, then seq 3 30ms later while seq 4 is waiting
        async def send_delayed(seq: int, delay: float) -> tuple[int, httpx.Response]:
            if delay:
                await asyncio.sleep(delay)
            resp = await client.post("/decide", json=by_seq[seq]["event"])
            return seq, resp

        results = await asyncio.gather(
            send_delayed(4, 0.0),
            send_delayed(3, 0.03),
        )
        for seq, resp in results:
            expected = by_seq[seq]
            assert resp.status_code == expected["status"]
            assert resp.json() == expected["body"]

        # seq 5, 6, 7
        for seq in (5, 6, 7):
            d = by_seq[seq]
            r = await client.post("/decide", json=d["event"])
            assert r.status_code == d["status"]
            actual = r.json()
            expected_body = d["body"]
            for key, val in expected_body.items():
                if key == "explanation":
                    assert isinstance(actual["explanation"], str) and actual["explanation"]
                else:
                    assert actual[key] == val, f"Mismatch on seq={seq} field={key}: {actual[key]} != {val}"
