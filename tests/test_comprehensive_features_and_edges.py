"""Comprehensive tests for all Section 2 features, compiler edge cases, 422 recovery, and session isolation."""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any

import httpx
import pytest

from app.compiler import compile_rule_deterministic
from app.features import MISSING, compute_builtin_fact, compute_feature, make_history_event
from app.main import app


def _dt(s: str) -> datetime:
    return datetime.fromisoformat(s)


def test_all_remaining_features() -> None:
    t0 = _dt("2026-12-10T22:00:00+06:00")
    t16 = _dt("2026-12-10T22:16:00+06:00")
    t20 = _dt("2026-12-10T22:20:00+06:00")

    history = [
        make_history_event(
            2,
            "DEVICE_CHANGE",
            t0,
            {"customer": {"id": "C-1"}, "old_device_id": "D-0", "new_device_id": "D-1"},
        ),
        make_history_event(
            3,
            "PASSWORD_RESET",
            _dt("2026-12-10T22:02:00+06:00"),
            {"customer": {"id": "C-1"}, "device_id": "D-1", "method": "SMS_OTP"},
        ),
        make_history_event(
            4,
            "LOGIN",
            _dt("2026-12-10T22:03:00+06:00"),
            {"customer": {"id": "C-1"}, "device_id": "D-1", "geo": "Dhaka", "success": True},
        ),
        make_history_event(
            5,
            "LOGIN",
            _dt("2026-12-10T22:04:00+06:00"),
            {"customer": {"id": "C-2"}, "device_id": "D-1", "geo": "Dhaka", "success": False},
        ),
        make_history_event(
            6,
            "MFS_CASHOUT",
            _dt("2026-12-10T22:05:00+06:00"),
            {
                "customer": {"id": "C-1"},
                "account_id": "A-1",
                "amount": 12000,
                "agent_id": "AG-1",
                "device_id": "D-1",  # MFS_CASHOUT schema doesn't require device_id, only testing cashout fields
                "memo": "cash out 1",
            },
        ),
        make_history_event(
            7,
            "CARD_TXN",
            _dt("2026-12-10T22:12:00+06:00"),
            {"customer": {"id": "C-1"}, "account_id": "A-1", "amount": 50, "card_id": "CARD-1"},
        ),
        make_history_event(
            8,
            "BILL_PAY",
            _dt("2026-12-10T22:15:00+06:00"),
            {"customer": {"id": "C-1"}, "account_id": "A-1", "amount": 800, "biller_category": "GAS"},
        ),
        make_history_event(
            9,
            "TRANSFER",
            t16,
            {
                "customer": {"id": "C-1"},
                "account_id": "A-1",
                "amount": 15000,
                "device_id": "D-1",
                "counterparty": {"account_id": "X-9", "first_seen": None},
            },
        ),
    ]

    cur = make_history_event(
        10,
        "CARD_TXN",
        t20,
        {
            "customer": {"id": "C-1"},
            "account_id": "A-1",
            "amount": 200,
            "card_id": "CARD-1",
            "device_id": "D-1",
        },
    )

    assert compute_feature("f.new_device", current_event=cur, history=history) == "D-1"
    assert compute_feature("f.mins_since_device_change", current_event=cur, history=history) == 20
    assert compute_feature("f.last_reset_method", current_event=cur, history=history) == "SMS_OTP"
    assert compute_feature("f.mins_since_reset", current_event=cur, history=history) == 18
    assert compute_feature("f.mins_since_login", current_event=cur, history=history) == 17
    assert compute_feature("f.mins_since_fail", current_event=cur, history=history) is MISSING  # C-2 failed, not C-1
    assert compute_feature("f.mins_since_out", current_event=cur, history=history) == 4  # seq 9 was 22:16 (4m before 22:20)
    assert compute_feature("f.bills_20m", current_event=cur, history=history) == 1
    assert compute_feature("f.card_cnt_5m", current_event=cur, history=history) == 0
    assert compute_feature("f.card_count_10m", current_event=cur, history=history) == 1  # 22:12 is 8m before 22:20
    assert compute_feature("f.card_txn_15m", current_event=cur, history=history) == 1
    assert compute_feature("f.card_30m", current_event=cur, history=history) == 1
    assert compute_feature("f.small_card_10m", current_event=cur, history=history) == 1
    assert compute_feature("f.card_max_30m", current_event=cur, history=history) == 50
    assert compute_feature("f.card_max_120m", current_event=cur, history=history) == 200  # includes current event
    assert compute_feature("f.cash_count_60m", current_event=cur, history=history) == 1
    assert compute_feature("f.cash_max_45m", current_event=cur, history=history) == 12000
    assert compute_feature("f.agents_90m", current_event=cur, history=history) == 1
    # Device features must be MISSING on CARD_TXN (no documented device_id) and work on TRANSFER
    assert compute_feature("f.dev_fail_30m", current_event=cur, history=history) is MISSING

    cur_tr = make_history_event(
        11,
        "TRANSFER",
        t20,
        {
            "customer": {"id": "C-1"},
            "account_id": "A-1",
            "amount": 500,
            "device_id": "D-1",
            "counterparty": {"account_id": "X-9", "first_seen": None},
        },
    )
    assert compute_feature("f.dev_fail_30m", current_event=cur_tr, history=history) == 1
    assert compute_feature("f.dev_people_60m", current_event=cur_tr, history=history) == 2
    assert compute_feature("f.dev_big_60m", current_event=cur_tr, history=history) == 1  # seq 9 transfer 15000 on D-1
    assert compute_feature("f.devices_60m", current_event=cur_tr, history=history) == 1
    assert compute_feature("f.cust_amt_60m", current_event=cur_tr, history=history) == 15000
    assert compute_feature("f.out_sum_30m", current_event=cur_tr, history=history) == 27850
    assert compute_feature("f.out_sum_30m_inc", current_event=cur_tr, history=history) == 28350

    # Beneficiary add built-in fact
    ben_ts = _dt("2026-12-10T22:10:30+06:00")
    tr_cur = {
        "customer": {"id": "C-1"},
        "counterparty": {"account_id": "X-9", "first_seen": None},
    }
    mins = compute_builtin_fact(
        "counterparty.mins_since_beneficiary_add",
        event_type="TRANSFER",
        ts=t20,
        payload=tr_cur,
        account_balance=1000,
        confirmed_fraud_payees=set(),
        last_beneficiary_add_ts={("C-1", "X-9"): ben_ts},
    )
    assert mins == 9  # 9m 30s rounds down to 9


def test_compiler_variations_and_undefined_windows() -> None:
    # Undefined window (5m for out_count) must map to __unknown__
    r_unk = compile_rule_deterministic(
        "R-UNK-W",
        10,
        True,
        "If the number of outgoing payments (transfers, MFS cash-outs, card payments or bill payments) from the same account in the 5 minutes before this one is 3 or more, then hold it for the analysts as card testing, and keep checking the rest.",
    )
    assert r_unk.when["fact"] == "__unknown__"

    # Empty list literal
    r_empty_list = compile_rule_deterministic(
        "R-EL",
        10,
        True,
        "If the event's rail is one of an empty list of values, which is never true, then decline it as mule activity, and don't check any further rules.",
    )
    assert r_empty_list.when == {"fact": "event.rail", "op": "in", "value": []}

    # is_missing + string literal typed
    r_str = compile_rule_deterministic(
        "R-STR",
        10,
        True,
        'If the memo is missing or null, and the amount equals the string "7000", then hold it for the analysts as mule activity, and keep checking the rest.',
    )
    assert r_str.when == {
        "all": [
            {"fact": "event.memo", "op": "is_missing", "value": None},
            {"fact": "event.amount", "op": "eq", "value": "7000"},
        ]
    }


@pytest.mark.anyio
async def test_422_recovery_and_concurrent_session_isolation() -> None:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Session A fails compilation on SESSION_START -> 422, duplicate returns 422, night still works with default!
        bad_start: dict[str, Any] = {
            "session_id": "S-BAD-START",
            "seq": 1,
            "type": "SESSION_START",
            "ts": "2026-12-10T22:00:00+06:00",
            "received_at": "2026-12-10T22:00:00+06:00",
            "config": {
                "night_start": "2026-12-10T22:00:00+06:00",
                "night_end": "2026-12-11T04:00:00+06:00",
                "hold_capacity_per_hour": 2,
                "gap_timeout_ms": 1500,
                "accounts": [{"account_id": "A-1", "customer_id": "C-1", "balance": 5000}],
                "rules": {
                    "version": "R-BAD",
                    "default": {"decision": "HOLD", "reason": "MULE_ACTIVITY"},
                    "rules": [{"id": "R1", "priority": 1, "enabled": True, "text": "unparseable rule"}],
                },
            },
        }
        r1 = await client.post("/decide", json=bad_start)
        assert r1.status_code == 422 and r1.json() == {"error": "COMPILATION_FAILED"}

        # Duplicate gets same 422
        r1_dup = await client.post("/decide", json=bad_start)
        assert r1_dup.status_code == 422 and r1_dup.json() == {"error": "COMPILATION_FAILED"}

        # Subsequent event gets default (HOLD, MULE_ACTIVITY)
        r2 = await client.post(
            "/decide",
            json={
                "session_id": "S-BAD-START",
                "seq": 2,
                "type": "BILL_PAY",
                "ts": "2026-12-10T22:05:00+06:00",
                "received_at": "2026-12-10T22:05:00+06:00",
                "customer": {
                    "id": "C-1",
                    "segment": "GENERAL",
                    "age_band": "26-35",
                    "account_age_days": 100,
                    "last_active_days": 1,
                    "avg_monthly_out": 5000,
                    "home_geo": "Dhaka",
                },
                "account_id": "A-1",
                "amount": 1000,
                "biller_category": "ELECTRICITY",
            },
        )
        assert r2.status_code == 200
        assert r2.json()["decision"] == "HOLD"
        assert r2.json()["reason_codes"] == ["MULE_ACTIVITY"]
        assert r2.json()["balance_after"] == 4000

        # Concurrent isolated sessions S-ISO-1 and S-ISO-2
        async def run_iso(sid: str, bal: int) -> int:
            await client.post(
                "/decide",
                json={
                    "session_id": sid,
                    "seq": 1,
                    "type": "SESSION_START",
                    "ts": "2026-12-10T22:00:00+06:00",
                    "received_at": "2026-12-10T22:00:00+06:00",
                    "config": {
                        "night_start": "2026-12-10T22:00:00+06:00",
                        "night_end": "2026-12-11T04:00:00+06:00",
                        "hold_capacity_per_hour": 5,
                        "gap_timeout_ms": 1500,
                        "accounts": [{"account_id": "A-SHARED", "customer_id": "C-SHARED", "balance": bal}],
                        "rules": {"version": "V1", "default": {"decision": "APPROVE", "reason": "NONE"}, "rules": []},
                    },
                },
            )
            resp = await client.post(
                "/decide",
                json={
                    "session_id": sid,
                    "seq": 2,
                    "type": "BILL_PAY",
                    "ts": "2026-12-10T22:05:00+06:00",
                    "received_at": "2026-12-10T22:05:00+06:00",
                    "customer": {
                        "id": "C-SHARED",
                        "segment": "GENERAL",
                        "age_band": "26-35",
                        "account_age_days": 10,
                        "last_active_days": 1,
                        "avg_monthly_out": 1000,
                        "home_geo": "Dhaka",
                    },
                    "account_id": "A-SHARED",
                    "amount": 500,
                    "biller_category": "WATER",
                },
            )
            return resp.json()["balance_after"]

        b1, b2 = await asyncio.gather(run_iso("S-ISO-1", 10000), run_iso("S-ISO-2", 2000))
        assert b1 == 9500
        assert b2 == 1500
