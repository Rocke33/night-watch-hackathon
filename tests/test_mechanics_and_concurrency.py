"""Tests for bank mechanics, concurrency, out-of-order/dropped seq, idempotency, and validation."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
import pytest

from app.main import app


def _cust(cid: str = "C-1") -> dict[str, Any]:
    return {
        "id": cid,
        "segment": "SALARIED",
        "age_band": "26-35",
        "account_age_days": 400,
        "last_active_days": 2,
        "avg_monthly_out": 20000,
        "home_geo": "Dhaka",
    }


def _session_start(
    sid: str,
    *,
    accounts: list[dict[str, Any]],
    rules: list[dict[str, Any]] | None = None,
    hold_cap: int = 5,
    gap_ms: int = 1500,
) -> dict[str, Any]:
    return {
        "session_id": sid,
        "seq": 1,
        "type": "SESSION_START",
        "ts": "2026-12-10T22:00:00+06:00",
        "received_at": "2026-12-10T22:00:00+06:00",
        "config": {
            "night_start": "2026-12-10T22:00:00+06:00",
            "night_end": "2026-12-11T04:00:00+06:00",
            "hold_capacity_per_hour": hold_cap,
            "gap_timeout_ms": gap_ms,
            "accounts": accounts,
            "rules": {
                "version": "R-1",
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": rules or [],
            },
        },
    }


def _transfer(
    sid: str,
    seq: int,
    *,
    acc: str = "A-1",
    cid: str = "C-1",
    amount: int = 1000,
    rail: str = "NPSB",
    cp_acc: str = "X-999",
    ts: str = "2026-12-10T22:05:00+06:00",
) -> dict[str, Any]:
    return {
        "session_id": sid,
        "seq": seq,
        "type": "TRANSFER",
        "ts": ts,
        "received_at": ts,
        "customer": _cust(cid),
        "account_id": acc,
        "amount": amount,
        "rail": rail,
        "device_id": "D-1",
        "geo": "Dhaka",
        "counterparty": {
            "account_id": cp_acc,
            "bank": "Demo Bank",
            "name": "Receiver",
            "first_seen": None,
        },
    }


@pytest.mark.anyio
async def test_validation_errors() -> None:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Malformed JSON
        r = await client.post("/decide", content=b"{bad", headers={"content-type": "application/json"})
        assert r.status_code == 400 and r.json() == {"error": "MALFORMED_JSON"}

        # Non-object JSON
        r = await client.post("/decide", json=[1, 2, 3])
        assert r.status_code == 400 and r.json() == {"error": "MALFORMED_JSON"}

        # Unknown session
        r = await client.post("/decide", json=_transfer("NO-SUCH-SESSION", 2))
        assert r.status_code == 400 and r.json() == {"error": "UNKNOWN_SESSION"}

        # Unknown type
        bad_type = _transfer("NO-SUCH-SESSION", 2)
        bad_type["type"] = "WIRE_MAGIC"
        r = await client.post("/decide", json=bad_type)
        assert r.status_code == 400 and r.json() == {"error": "UNKNOWN_TYPE"}

        # Start session
        r = await client.post(
            "/decide",
            json=_session_start("S-VAL", accounts=[{"account_id": "A-1", "customer_id": "C-1", "balance": 5000}]),
        )
        assert r.status_code == 200

        # Non-positive amount -> INVALID_FIELD (does not take seq 2)
        r = await client.post("/decide", json=_transfer("S-VAL", 2, amount=0))
        assert r.status_code == 400 and r.json() == {"error": "INVALID_FIELD"}

        # Unknown account -> UNKNOWN_ACCOUNT (does not take seq 2)
        r = await client.post("/decide", json=_transfer("S-VAL", 2, acc="A-999"))
        assert r.status_code == 400 and r.json() == {"error": "UNKNOWN_ACCOUNT"}

        # Unknown internal counterparty account -> UNKNOWN_ACCOUNT
        r = await client.post("/decide", json=_transfer("S-VAL", 2, rail="INTERNAL", cp_acc="A-999"))
        assert r.status_code == 400 and r.json() == {"error": "UNKNOWN_ACCOUNT"}

        # Now valid seq 2 succeeds because invalid 400s did not consume seq 2!
        r = await client.post("/decide", json=_transfer("S-VAL", 2, amount=1000))
        assert r.status_code == 200
        assert r.json()["balance_after"] == 4000


@pytest.mark.anyio
async def test_rush_hour_concurrency_and_idempotency() -> None:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        await client.post(
            "/decide",
            json=_session_start("S-RUSH", accounts=[{"account_id": "A-1", "customer_id": "C-1", "balance": 10000}]),
        )

        # Send 20 concurrent 1000-Taka transfers (seqs 2..21); only first 10 can succeed, last 10 INSUFFICIENT_FUNDS
        reqs = [
            client.post(
                "/decide",
                json=_transfer(
                    "S-RUSH",
                    seq,
                    amount=1000,
                    ts=f"2026-12-10T22:00:{seq:02d}+06:00",
                ),
            )
            for seq in range(2, 22)
        ]
        resps = await asyncio.gather(*reqs)
        by_seq = {seq: resps[idx].json() for idx, seq in enumerate(range(2, 22))}

        for seq in range(2, 12):
            assert by_seq[seq]["decision"] == "APPROVE"
            assert by_seq[seq]["balance_after"] == 10000 - (seq - 1) * 1000
        for seq in range(12, 22):
            assert by_seq[seq]["decision"] == "DECLINE"
            assert by_seq[seq]["reason_codes"] == ["INSUFFICIENT_FUNDS"]
            assert by_seq[seq]["balance_after"] == 0

        # Duplicate replay returns exact first answer
        dup = await client.post(
            "/decide",
            json=_transfer("S-RUSH", 5, amount=1000, ts="2026-12-10T22:00:05+06:00"),
        )
        assert dup.status_code == 200
        assert dup.json() == by_seq[5]

        # Payload mismatch returns 409 PAYLOAD_MISMATCH
        mismatch = await client.post(
            "/decide",
            json=_transfer("S-RUSH", 5, amount=999, ts="2026-12-10T22:00:05+06:00"),
        )
        assert mismatch.status_code == 409 and mismatch.json() == {"error": "PAYLOAD_MISMATCH"}


@pytest.mark.anyio
async def test_dropped_event_gap_timeout_and_stale_seq() -> None:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        await client.post(
            "/decide",
            json=_session_start(
                "S-DROP",
                accounts=[{"account_id": "A-1", "customer_id": "C-1", "balance": 5000}],
                gap_ms=150,
            ),
        )
        # Drop seq 2; send seq 3
        r3 = await client.post("/decide", json=_transfer("S-DROP", 3, amount=500))
        assert r3.status_code == 200
        assert r3.json()["balance_after"] == 4500

        # Late copy of dropped seq 2 gets 409 STALE_SEQ
        r2 = await client.post("/decide", json=_transfer("S-DROP", 2, amount=500))
        assert r2.status_code == 409 and r2.json() == {"error": "STALE_SEQ"}


@pytest.mark.anyio
async def test_hold_capacity_analyst_verdicts_and_freeze() -> None:
    rules = [
        {
            "id": "R-HOLD",
            "priority": 10,
            "enabled": True,
            "text": "If the amount is 1000 Taka or more, and the amount is 4000 Taka or less, then hold it for the analysts as mule activity, and don't check any further rules.",
        },
        {
            "id": "R-FREEZE",
            "priority": 20,
            "enabled": True,
            "text": "If the amount is 5000 Taka or more, then decline it as account takeover, freeze the account, and don't check any further rules.",
        },
    ]
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        await client.post(
            "/decide",
            json=_session_start(
                "S-MECH",
                accounts=[
                    {"account_id": "A-1", "customer_id": "C-1", "balance": 20000},
                    {"account_id": "A-2", "customer_id": "C-2", "balance": 1000},
                ],
                rules=rules,
                hold_cap=2,
            ),
        )
        # seq 2: INTERNAL transfer 2000 -> HOLD (cap 1/2), A-1=18000, A-2 still 1000
        r2 = await client.post(
            "/decide",
            json=_transfer("S-MECH", 2, amount=2000, rail="INTERNAL", cp_acc="A-2", ts="2026-12-10T22:10:00+06:00"),
        )
        assert r2.json()["decision"] == "HOLD"
        assert r2.json()["balance_after"] == 18000

        # seq 3: transfer 2000 to X-FRAUD -> HOLD (cap 2/2), A-1=16000
        r3 = await client.post(
            "/decide",
            json=_transfer("S-MECH", 3, amount=2000, cp_acc="X-FRAUD", ts="2026-12-10T22:15:00+06:00"),
        )
        assert r3.json()["decision"] == "HOLD"
        assert r3.json()["balance_after"] == 16000

        # seq 4: capacity exceeded in hour 22 -> becomes APPROVE with HOLD_CAPACITY_EXCEEDED, matched_rules preserved
        r4 = await client.post(
            "/decide",
            json=_transfer("S-MECH", 4, amount=2000, cp_acc="X-OK", ts="2026-12-10T22:20:00+06:00"),
        )
        b4 = r4.json()
        assert b4["decision"] == "APPROVE"
        assert b4["reason_codes"] == ["HOLD_CAPACITY_EXCEEDED"]
        assert b4["matched_rules"] == ["R-HOLD"]
        assert b4["balance_after"] == 14000

        # seq 5: ANALYST_VERDICT LEGIT on seq 2 -> credits A-2 (1000 + 2000 = 3000)
        r5 = await client.post(
            "/decide",
            json={
                "session_id": "S-MECH",
                "seq": 5,
                "type": "ANALYST_VERDICT",
                "ts": "2026-12-10T22:25:00+06:00",
                "received_at": "2026-12-10T22:25:00+06:00",
                "ref_seq": 2,
                "verdict": "LEGIT",
            },
        )
        assert r5.status_code == 200

        # seq 6: ANALYST_VERDICT FRAUD on seq 3 -> releases 2000 back to A-1 (14000 + 2000 = 16000) + confirms X-FRAUD
        r6 = await client.post(
            "/decide",
            json={
                "session_id": "S-MECH",
                "seq": 6,
                "type": "ANALYST_VERDICT",
                "ts": "2026-12-10T22:26:00+06:00",
                "received_at": "2026-12-10T22:26:00+06:00",
                "ref_seq": 3,
                "verdict": "FRAUD",
            },
        )
        assert r6.status_code == 200

        # seq 7: RULES_UPDATE checks counterparty.confirmed_fraud
        await client.post(
            "/decide",
            json={
                "session_id": "S-MECH",
                "seq": 7,
                "type": "RULES_UPDATE",
                "ts": "2026-12-10T22:27:00+06:00",
                "received_at": "2026-12-10T22:27:00+06:00",
                "rules": {
                    "version": "R-2",
                    "default": {"decision": "APPROVE", "reason": "NONE"},
                    "rules": [
                        {
                            "id": "R-CF",
                            "priority": 1,
                            "enabled": True,
                            "text": "If the payee is a confirmed fraudster, then decline it as account takeover, freeze the account, and don't check any further rules.",
                        }
                    ],
                },
            },
        )

        # seq 8: transfer to X-FRAUD -> DECLINE + FREEZE, balance stays 16000
        r8 = await client.post(
            "/decide",
            json=_transfer("S-MECH", 8, amount=500, cp_acc="X-FRAUD", ts="2026-12-10T22:28:00+06:00"),
        )
        b8 = r8.json()
        assert b8["decision"] == "DECLINE"
        assert b8["actions"] == [{"type": "FREEZE", "account_id": "A-1"}]
        assert b8["balance_after"] == 16000
        assert b8["facts"] == {"counterparty.confirmed_fraud": True}

        # seq 9: money-out on frozen A-1 -> ACCOUNT_FROZEN
        r9 = await client.post(
            "/decide",
            json=_transfer("S-MECH", 9, amount=100, cp_acc="X-OK", ts="2026-12-10T22:29:00+06:00"),
        )
        assert r9.json()["reason_codes"] == ["ACCOUNT_FROZEN"]

        # seq 10: SALARY_CREDIT still credits frozen A-1 (16000 + 5000 = 21000)
        r10 = await client.post(
            "/decide",
            json={
                "session_id": "S-MECH",
                "seq": 10,
                "type": "SALARY_CREDIT",
                "ts": "2026-12-10T22:30:00+06:00",
                "received_at": "2026-12-10T22:30:00+06:00",
                "customer": _cust("C-1"),
                "account_id": "A-1",
                "amount": 5000,
                "source": "ACME Corp",
            },
        )
        assert r10.json()["decision"] == "APPROVE"
        assert r10.json()["balance_after"] == 21000
