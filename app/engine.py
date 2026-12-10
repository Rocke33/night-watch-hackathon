"""Rule condition evaluation and rule engine execution."""

from __future__ import annotations

import unicodedata
from datetime import datetime
from typing import Any

from app.features import MISSING, compute_builtin_fact, compute_feature, get_event_field
from app.models import (
    BUILTIN_FACTS,
    FEATURES,
    TRACKABLE_FACTS,
    CompiledRule,
    CompiledRuleset,
    HistoryEvent,
    is_strict_int,
)

DECISION_SEVERITY = {"APPROVE": 0, "HOLD": 1, "DECLINE": 2}


def _same_json_type(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool)
    if is_strict_int(a) or is_strict_int(b):
        return is_strict_int(a) and is_strict_int(b)
    return type(a) is type(b)


def _nfc_lower(s: str) -> str:
    return unicodedata.normalize("NFC", s).lower()


def eval_leaf(fact_val: Any, op: str, target: Any) -> bool:
    """Evaluate a single leaf condition strictly per Rule Language §1.4."""
    if op == "is_missing":
        return fact_val is MISSING

    if fact_val is MISSING:
        return False

    if op == "eq":
        return _same_json_type(fact_val, target) and fact_val == target

    if op == "neq":
        if not _same_json_type(fact_val, target):
            return False
        return fact_val != target

    if op in ("gt", "gte", "lt", "lte"):
        if not (is_strict_int(fact_val) and is_strict_int(target)):
            return False
        if op == "gt":
            return fact_val > target
        if op == "gte":
            return fact_val >= target
        if op == "lt":
            return fact_val < target
        return fact_val <= target

    if op in ("in", "not_in"):
        if not isinstance(target, list):
            return False
        matched = any(_same_json_type(fact_val, elem) and fact_val == elem for elem in target)
        return matched if op == "in" else not matched

    if op == "contains_any":
        if not isinstance(fact_val, str) or not isinstance(target, list):
            return False
        norm_fact = _nfc_lower(fact_val)
        for elem in target:
            if isinstance(elem, str) and _nfc_lower(elem) in norm_fact:
                return True
        return False

    return False


def eval_condition(
    node: dict[str, Any],
    fact_resolver: dict[str, Any],
    resolve_fn: Any,
) -> bool:
    """Recursively evaluate a compiled condition AST node."""
    if "all" in node:
        return all(eval_condition(child, fact_resolver, resolve_fn) for child in node["all"])
    if "any" in node:
        return any(eval_condition(child, fact_resolver, resolve_fn) for child in node["any"])
    if "not" in node:
        return not eval_condition(node["not"], fact_resolver, resolve_fn)

    fact_name = node["fact"]
    if fact_name not in fact_resolver:
        fact_resolver[fact_name] = resolve_fn(fact_name)
    fact_val = fact_resolver[fact_name]
    return eval_leaf(fact_val, node["op"], node.get("value"))


def extract_referenced_facts(node: dict[str, Any], out: list[str]) -> None:
    """Collect fact names in AST order (preserving appearance order)."""
    if "all" in node:
        for child in node["all"]:
            extract_referenced_facts(child, out)
    elif "any" in node:
        for child in node["any"]:
            extract_referenced_facts(child, out)
    elif "not" in node:
        extract_referenced_facts(node["not"], out)
    elif "fact" in node:
        f = node["fact"]
        if f not in out:
            out.append(f)


def evaluate_ruleset(
    ruleset: CompiledRuleset,
    *,
    current_event: HistoryEvent,
    history: list[HistoryEvent],
    account_balance: int,
    confirmed_fraud_payees: set[str],
    last_beneficiary_add_ts: dict[tuple[str, str], datetime],
) -> tuple[str, list[str], list[str], bool, dict[str, Any]]:
    """Evaluate all enabled rules in priority + code-point id order.

    Returns:
        (decision, reason_codes, matched_rule_ids, any_matched_decline_freeze, facts_dict)
    """
    enabled_rules = sorted(
        (r for r in ruleset.rules if r.enabled),
        key=lambda r: (r.priority, r.id),
    )

    def resolve_fact(name: str) -> Any:
        if name.startswith("event."):
            return get_event_field(current_event.payload, name)
        if name in BUILTIN_FACTS:
            return compute_builtin_fact(
                name,
                event_type=current_event.type,
                ts=current_event.ts,
                payload=current_event.payload,
                account_balance=account_balance,
                confirmed_fraud_payees=confirmed_fraud_payees,
                last_beneficiary_add_ts=last_beneficiary_add_ts,
            )
        if name in FEATURES:
            return compute_feature(
                name,
                current_event=current_event,
                history=history,
            )
        return MISSING

    # Precompute all trackable facts read by ANY enabled rule in the live ruleset
    fact_cache: dict[str, Any] = {}
    facts_output: dict[str, Any] = {}
    for rule in enabled_rules:
        for fname in rule.referenced_facts:
            if fname in TRACKABLE_FACTS and fname not in facts_output:
                if fname not in fact_cache:
                    fact_cache[fname] = resolve_fact(fname)
                val = fact_cache[fname]
                facts_output[fname] = None if val is MISSING else val

    matched_rules: list[str] = []
    matched_rule_objs: list[CompiledRule] = []

    for rule in enabled_rules:
        if eval_condition(rule.when, fact_cache, resolve_fact):
            matched_rules.append(rule.id)
            matched_rule_objs.append(rule)
            if rule.stop:
                break

    if not matched_rule_objs:
        return (
            ruleset.default_decision,
            [ruleset.default_reason],
            [],
            False,
            facts_output,
        )

    # Combine matched rules: highest severity decision (DECLINE > HOLD > APPROVE),
    # ordered unique non-NONE reasons (or ["NONE"] if all NONE).
    final_decision = max(
        (r.then.decision for r in matched_rule_objs),
        key=lambda d: DECISION_SEVERITY[d],
    )
    reasons: list[str] = []
    for r in matched_rule_objs:
        if r.then.reason != "NONE" and r.then.reason not in reasons:
            reasons.append(r.then.reason)
    if not reasons:
        reasons = ["NONE"]

    any_freeze = (
        final_decision == "DECLINE"
        and any(r.then.decision == "DECLINE" and r.then.freeze for r in matched_rule_objs)
    )

    return final_decision, reasons, matched_rules, any_freeze, facts_output
