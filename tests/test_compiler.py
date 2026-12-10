"""Unit tests for the deterministic English-to-rule compiler."""

from __future__ import annotations

import pytest

from app.compiler import CompilationError, compile_rule_deterministic, compile_ruleset


def test_compile_night0_r1_and_r2() -> None:
    r1 = compile_rule_deterministic(
        "R-ATO-02",
        10,
        True,
        "If the customer's SIM was swapped 60 minutes ago or less, and it's a transfer to a payee they have never paid before, and on top of both of those either the amount is 50000 Taka or more or the account has already sent 1 or more outgoing payments (transfers, MFS cash-outs, card payments or bill payments) in the 10 minutes before this one, then decline it as an account takeover, freeze the account, and don't check any further rules.",
    )
    assert r1.when == {
        "all": [
            {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
            {"fact": "counterparty.is_new", "op": "eq", "value": True},
            {
                "any": [
                    {"fact": "event.amount", "op": "gte", "value": 50000},
                    {"fact": "f.out_count_10m", "op": "gte", "value": 1},
                ]
            },
        ]
    }
    assert r1.then.decision == "DECLINE"
    assert r1.then.reason == "ACCOUNT_TAKEOVER"
    assert r1.then.freeze is True
    assert r1.stop is True

    r2 = compile_rule_deterministic(
        "R-ATO-02",
        10,
        True,
        "Decline it as an account takeover and freeze the account when three things come together: the customer's latest SIM swap was 60 minutes ago or less, it's a transfer to a payee this customer has never paid before, and either the amount is at least 50000 Taka or this account already made at least 1 outgoing payment (a transfer, MFS cash-out, card payment or bill payment) in the 10 minutes before this one. Once that matches, don't check any further rules.",
    )
    assert r2.when == r1.when
    assert r2.then == r1.then
    assert r2.stop is True

    r3 = compile_rule_deterministic(
        "R-ATO-03",
        20,
        True,
        "If the customer has failed to log in 2 or more times in the 45 minutes before this event, and their SIM was swapped 60 minutes ago or less, hold it for the analysts as an account takeover, and keep checking the rest.",
    )
    assert r3.when == {
        "all": [
            {"fact": "f.failed_logins_45m", "op": "gte", "value": 2},
            {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
        ]
    }
    assert r3.then.decision == "HOLD"
    assert r3.then.reason == "ACCOUNT_TAKEOVER"
    assert r3.then.freeze is False
    assert r3.stop is False


def test_compile_operators_and_conventions() -> None:
    # contains_any, not_in single item, is_missing, typed literal, not group
    r = compile_rule_deterministic(
        "R-TEST-1",
        5,
        True,
        'If the memo contains any of these, ignoring case: "Cash", "বিকাশ", and the merchant\'s country is none of these: "BD", and whether the payee is new equals the number 1, then hold it for the analysts as social engineering scam, and keep checking the rest.',
    )
    assert r.when == {
        "all": [
            {"fact": "event.memo", "op": "contains_any", "value": ["Cash", "বিকাশ"]},
            {"fact": "event.merchant.country", "op": "not_in", "value": ["BD"]},
            {"fact": "counterparty.is_new", "op": "eq", "value": 1},
        ]
    }

    r_not = compile_rule_deterministic(
        "R-NOT-1",
        5,
        True,
        "If it is not the case that the login worked is true, and the customer's segment is elderly customers, then decline it as dormant reactivation, and don't check any further rules.",
    )
    assert r_not.when == {
        "all": [
            {"not": {"fact": "event.success", "op": "eq", "value": True}},
            {"fact": "event.customer.segment", "op": "eq", "value": "ELDERLY"},
        ]
    }
    assert r_not.then.reason == "DORMANT_REACTIVATION"
    assert r_not.then.freeze is False


def test_compile_unknown_feature_maps_to_missing_fact() -> None:
    r = compile_rule_deterministic(
        "R-UNK",
        10,
        True,
        "If the risk score is 80 or more, then hold it for the analysts as card testing, and keep checking the rest.",
    )
    assert r.when["fact"] == "__unknown__"
    assert r.referenced_facts == ("__unknown__",)


def test_compile_empty_groups_and_failure() -> None:
    r = compile_rule_deterministic(
        "R-EMPTY",
        10,
        True,
        "If all of an empty list of conditions are met, which is always true, then approve it with no fraud reason, and keep checking the rest.",
    )
    assert r.when == {"all": []}
    assert r.then.decision == "APPROVE"
    assert r.then.reason == "NONE"

    with pytest.raises(CompilationError):
        compile_ruleset({
            "version": "BAD",
            "default": {"decision": "APPROVE", "reason": "NONE"},
            "rules": [{"id": "R1", "priority": 1, "enabled": True, "text": "nonsense gibberish"}],
        })


def test_compile_inner_threshold_features_and_two_sentence_outcomes() -> None:
    r_dev = compile_rule_deterministic(
        "R-DEV-BIG",
        10,
        True,
        "The number of earlier transfers or MFS cash-outs of the same device whose amount is at least 10000 in the 60 minutes before this event is 2 or more. Decline it as account takeover, and don't check any further rules.",
    )
    assert r_dev.when == {"fact": "f.dev_big_60m", "op": "gte", "value": 2}
    assert r_dev.then.decision == "DECLINE"
    assert r_dev.then.reason == "ACCOUNT_TAKEOVER"
    assert r_dev.stop is True

    r_card = compile_rule_deterministic(
        "R-SMALL-CARD",
        20,
        True,
        "If the number of earlier card payments of the same card whose amount is at most 100 in the 10 minutes before this event is at least 3. When that happens, hold it for the analysts as card testing, and keep checking the rest.",
    )
    assert r_card.when == {"fact": "f.small_card_10m", "op": "gte", "value": 3}
    assert r_card.then.decision == "HOLD"
    assert r_card.then.reason == "CARD_TESTING"
    assert r_card.stop is False

    r_lead_period = compile_rule_deterministic(
        "R-LEAD-PERIOD",
        30,
        True,
        "Hold it for the analysts as mule activity. If the amount is 25000 Taka or more, keep checking the rest.",
    )
    assert r_lead_period.when == {"fact": "event.amount", "op": "gte", "value": 25000}
    assert r_lead_period.then.decision == "HOLD"
    assert r_lead_period.then.reason == "MULE_ACTIVITY"
    assert r_lead_period.stop is False
