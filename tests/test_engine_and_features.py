"""Tests for rule engine semantics, operators, built-in facts, and all history features."""

from __future__ import annotations

from datetime import datetime

from app.engine import eval_leaf, evaluate_ruleset
from app.features import MISSING, compute_builtin_fact, compute_feature, make_history_event
from app.models import CompiledOutcome, CompiledRule, CompiledRuleset, DHAKA_TZ


def _dt(s: str) -> datetime:
    return datetime.fromisoformat(s)


def test_strict_types_missing_and_unicode_nfc() -> None:
    # Missing fails even neq and not_in
    assert eval_leaf(MISSING, "is_missing", None) is True
    assert eval_leaf(MISSING, "neq", 1) is False
    assert eval_leaf(MISSING, "not_in", ["A"]) is False

    # Bool != int
    assert eval_leaf(True, "eq", 1) is False
    assert eval_leaf(True, "neq", 1) is False
    assert eval_leaf(True, "gt", 0) is False
    assert eval_leaf(True, "in", [1, "true"]) is False
    assert eval_leaf(True, "not_in", [1]) is True

    # Empty lists
    assert eval_leaf("X", "in", []) is False
    assert eval_leaf("X", "not_in", []) is True
    assert eval_leaf("X", "contains_any", []) is False
    assert eval_leaf("X", "contains_any", [""]) is True

    # Unicode NFC normalization + case-insensitive substring (NFD e + combining acute vs NFC é)
    nfd = "Cafe\u0301 Bonus"
    nfc_query = ["café"]
    assert eval_leaf(nfd, "contains_any", nfc_query) is True

    # 64-bit integer comparison
    big = 10_000_000_000
    assert eval_leaf(big, "gt", 9_999_999_999) is True


def test_priority_tiebreak_disabled_facts_and_combine_rules() -> None:
    rules = CompiledRuleset(
        version="V1",
        default_decision="APPROVE",
        default_reason="NONE",
        rules=(
            CompiledRule(
                id="R-B",
                priority=10,
                enabled=True,
                when={"fact": "event.amount", "op": "gte", "value": 100},
                then=CompiledOutcome("DECLINE", "MULE_ACTIVITY", freeze=True),
                stop=False,
                referenced_facts=("event.amount",),
            ),
            CompiledRule(
                id="R-A",
                priority=10,
                enabled=True,
                when={"fact": "txn.hour", "op": "gte", "value": 0},
                then=CompiledOutcome("HOLD", "ACCOUNT_TAKEOVER", freeze=False),
                stop=False,
                referenced_facts=("txn.hour",),
            ),
            CompiledRule(
                id="R-DISABLED",
                priority=1,
                enabled=False,
                when={"all": []},
                then=CompiledOutcome("DECLINE", "CARD_TESTING", freeze=True),
                stop=True,
                referenced_facts=("f.card_30m",),
            ),
        ),
    )
    payload = {
        "session_id": "S1",
        "seq": 2,
        "type": "BILL_PAY",
        "ts": "2026-12-10T23:05:00+06:00",
        "received_at": "2026-12-10T23:05:00+06:00",
        "customer": {
            "id": "C-1",
            "segment": "GENERAL",
            "age_band": "26-35",
            "account_age_days": 100,
            "last_active_days": 1,
            "avg_monthly_out": 1000,
            "home_geo": "Dhaka",
        },
        "account_id": "A-1",
        "amount": 500,
        "biller_category": "ELECTRICITY",
    }
    ev = make_history_event(2, "BILL_PAY", _dt(payload["ts"]), payload)
    dec, reasons, matched, freeze, facts = evaluate_ruleset(
        rules,
        current_event=ev,
        history=[],
        account_balance=1000,
        confirmed_fraud_payees=set(),
        last_beneficiary_add_ts={},
    )
    # R-A evaluates before R-B (same priority 10, 'R-A' < 'R-B')
    assert matched == ["R-A", "R-B"]
    # DECLINE beats HOLD
    assert dec == "DECLINE"
    assert reasons == ["ACCOUNT_TAKEOVER", "MULE_ACTIVITY"]
    assert freeze is True
    # Only enabled rule trackable facts appear (not event.amount, not disabled f.card_30m)
    assert facts == {"txn.hour": 23}


def test_builtin_facts_and_features() -> None:
    ts1 = _dt("2026-12-10T22:00:00+06:00")
    ts2 = _dt("2026-12-10T22:20:00+06:00")
    ts3 = _dt("2026-12-10T22:30:00+06:00")

    h1 = make_history_event(
        2,
        "TRANSFER",
        ts1,
        {
            "customer": {"id": "C-1"},
            "account_id": "A-1",
            "amount": 5000,
            "device_id": "D-1",
            "counterparty": {"account_id": "X-1", "first_seen": None},
            "memo": "first memo",
        },
    )
    h2 = make_history_event(
        3,
        "TRANSFER",
        ts2,
        {
            "customer": {"id": "C-1"},
            "account_id": "A-1",
            "amount": 7000,
            "device_id": "D-1",
            "counterparty": {"account_id": "X-1", "first_seen": "2026-12-01"},
            # memo omitted! f.last_memo must see missing because latest transfer had no memo
        },
    )
    cur = make_history_event(
        4,
        "TRANSFER",
        ts3,
        {
            "customer": {"id": "C-1", "avg_monthly_out": 0, "home_geo": "Dhaka"},
            "account_id": "A-1",
            "amount": 250,
            "device_id": "D-1",
            "geo": "Dhaka",
            "counterparty": {"account_id": "X-1", "first_seen": "2026-12-08"},
        },
    )
    history = [h1, h2]

    assert compute_feature("f.last_memo", current_event=cur, history=history) is MISSING
    assert compute_feature("f.out_sum_30m", current_event=cur, history=history) == 12000
    assert compute_feature("f.out_sum_30m_inc", current_event=cur, history=history) == 12250
    assert compute_feature("f.out_count_10m", current_event=cur, history=history) == 1
    assert compute_feature("f.out_new_sum_90m", current_event=cur, history=history) == 5000
    assert compute_feature("f.tr_max_60m", current_event=cur, history=history) == 7000
    assert compute_feature("f.senders_to_cp_60m", current_event=cur, history=history) == 1
    assert compute_feature("f.card_30m", current_event=cur, history=history) is MISSING

    # Built-ins
    assert (
        compute_builtin_fact(
            "txn.amount_pct_of_monthly_avg",
            event_type="TRANSFER",
            ts=ts3,
            payload=cur.payload,
            account_balance=1000,
            confirmed_fraud_payees=set(),
            last_beneficiary_add_ts={},
        )
        == 25000
    )
    assert (
        compute_builtin_fact(
            "counterparty.first_seen_days",
            event_type="TRANSFER",
            ts=ts3,
            payload=cur.payload,
            account_balance=1000,
            confirmed_fraud_payees=set(),
            last_beneficiary_add_ts={},
        )
        == 2
    )
    assert (
        compute_builtin_fact(
            "txn.geo_is_home",
            event_type="TRANSFER",
            ts=ts3,
            payload=cur.payload,
            account_balance=1000,
            confirmed_fraud_payees=set(),
            last_beneficiary_add_ts={},
        )
        is True
    )
