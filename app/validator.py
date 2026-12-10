"""Strict JSON parsing and event schema validation."""

from __future__ import annotations

import json
import re
from datetime import date, datetime
from typing import Any

from app.models import (
    AGE_BANDS,
    CUSTOMER_SEGMENTS,
    DECISIONS,
    ENTRY_MODES,
    EVENT_TYPES,
    FRAUD_REASONS,
    MONEY_TYPES,
    RAILS,
    VERDICTS,
    is_strict_int,
)

TIMESTAMP_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\+06:00$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class ValidationError(Exception):
    def __init__(self, status: int, code: str) -> None:
        super().__init__(code)
        self.status = status
        self.code = code


def _reject_json_constant(val: str) -> Any:
    raise ValueError(f"Invalid JSON constant: {val}")


def parse_json_object(raw_body: bytes) -> dict[str, Any]:
    if not raw_body:
        raise ValidationError(400, "MALFORMED_JSON")
    try:
        text = raw_body.decode("utf-8")
        obj = json.loads(text, parse_constant=_reject_json_constant)
    except Exception as exc:
        raise ValidationError(400, "MALFORMED_JSON") from exc
    if not isinstance(obj, dict):
        raise ValidationError(400, "MALFORMED_JSON")
    return obj


def _require_key(obj: dict[str, Any], key: str) -> Any:
    if key not in obj or obj[key] is None:
        raise ValidationError(400, "MISSING_FIELD")
    return obj[key]


def _require_nonempty_str(obj: dict[str, Any], key: str) -> str:
    val = _require_key(obj, key)
    if not isinstance(val, str) or val == "":
        raise ValidationError(400, "INVALID_FIELD")
    return val


def _require_str(obj: dict[str, Any], key: str) -> str:
    val = _require_key(obj, key)
    if not isinstance(val, str):
        raise ValidationError(400, "INVALID_FIELD")
    return val


def _require_int(obj: dict[str, Any], key: str, *, min_val: int | None = None) -> int:
    val = _require_key(obj, key)
    if not is_strict_int(val):
        raise ValidationError(400, "INVALID_FIELD")
    if min_val is not None and val < min_val:
        raise ValidationError(400, "INVALID_FIELD")
    return val


def _require_bool(obj: dict[str, Any], key: str) -> bool:
    val = _require_key(obj, key)
    if not isinstance(val, bool):
        raise ValidationError(400, "INVALID_FIELD")
    return val


def parse_timestamp(val: Any) -> datetime:
    if not isinstance(val, str) or not TIMESTAMP_RE.match(val):
        raise ValidationError(400, "INVALID_FIELD")
    try:
        return datetime.fromisoformat(val)
    except ValueError as exc:
        raise ValidationError(400, "INVALID_FIELD") from exc


def _require_timestamp(obj: dict[str, Any], key: str) -> datetime:
    val = _require_key(obj, key)
    return parse_timestamp(val)


def _validate_customer(obj: dict[str, Any]) -> None:
    cust = _require_key(obj, "customer")
    if not isinstance(cust, dict):
        raise ValidationError(400, "INVALID_FIELD")
    _require_nonempty_str(cust, "id")
    seg = _require_str(cust, "segment")
    if seg not in CUSTOMER_SEGMENTS:
        raise ValidationError(400, "INVALID_FIELD")
    age_band = _require_str(cust, "age_band")
    if age_band not in AGE_BANDS:
        raise ValidationError(400, "INVALID_FIELD")
    _require_int(cust, "account_age_days", min_val=0)
    _require_int(cust, "last_active_days", min_val=0)
    _require_int(cust, "avg_monthly_out", min_val=0)
    _require_nonempty_str(cust, "home_geo")


def _validate_rules_block(rules_obj: Any) -> None:
    if not isinstance(rules_obj, dict):
        raise ValidationError(400, "INVALID_FIELD")
    _require_nonempty_str(rules_obj, "version")
    default = _require_key(rules_obj, "default")
    if not isinstance(default, dict):
        raise ValidationError(400, "INVALID_FIELD")
    dec = _require_str(default, "decision")
    if dec not in DECISIONS:
        raise ValidationError(400, "INVALID_FIELD")
    reason = _require_str(default, "reason")
    if reason not in FRAUD_REASONS:
        raise ValidationError(400, "INVALID_FIELD")
    rules_list = _require_key(rules_obj, "rules")
    if not isinstance(rules_list, list):
        raise ValidationError(400, "INVALID_FIELD")
    for item in rules_list:
        if not isinstance(item, dict):
            raise ValidationError(400, "INVALID_FIELD")
        _require_nonempty_str(item, "id")
        _require_int(item, "priority")
        _require_bool(item, "enabled")
        _require_str(item, "text")


def _validate_config(config: Any) -> None:
    if not isinstance(config, dict):
        raise ValidationError(400, "INVALID_FIELD")
    _require_timestamp(config, "night_start")
    _require_timestamp(config, "night_end")
    _require_int(config, "hold_capacity_per_hour", min_val=0)
    _require_int(config, "gap_timeout_ms", min_val=0)
    accounts = _require_key(config, "accounts")
    if not isinstance(accounts, list):
        raise ValidationError(400, "INVALID_FIELD")
    for acc in accounts:
        if not isinstance(acc, dict):
            raise ValidationError(400, "INVALID_FIELD")
        _require_nonempty_str(acc, "account_id")
        _require_nonempty_str(acc, "customer_id")
        _require_int(acc, "balance", min_val=0)
    rules = _require_key(config, "rules")
    _validate_rules_block(rules)


def validate_event_envelope_and_fields(
    payload: dict[str, Any],
    *,
    session_exists: bool,
    known_accounts: set[str] | None,
) -> tuple[str, int, str, datetime]:
    """Validate envelope, session existence, type-specific fields, and account existence.

    Returns (session_id, seq, event_type, ts_dt).
    """
    session_id = _require_nonempty_str(payload, "session_id")
    seq = _require_int(payload, "seq", min_val=1)
    event_type = _require_str(payload, "type")
    if event_type not in EVENT_TYPES:
        raise ValidationError(400, "UNKNOWN_TYPE")

    ts_dt = _require_timestamp(payload, "ts")
    received_dt = _require_timestamp(payload, "received_at")
    if received_dt < ts_dt:
        raise ValidationError(400, "INVALID_FIELD")

    if event_type != "SESSION_START" and not session_exists:
        raise ValidationError(400, "UNKNOWN_SESSION")

    if event_type == "SESSION_START":
        if seq != 1:
            raise ValidationError(400, "INVALID_FIELD")
        config = _require_key(payload, "config")
        _validate_config(config)
    elif event_type == "RULES_UPDATE":
        rules = _require_key(payload, "rules")
        _validate_rules_block(rules)
    elif event_type == "SESSION_END":
        pass
    elif event_type == "ANALYST_VERDICT":
        _require_int(payload, "ref_seq", min_val=1)
        verdict = _require_str(payload, "verdict")
        if verdict not in VERDICTS:
            raise ValidationError(400, "INVALID_FIELD")
    elif event_type == "SIM_SWAP":
        _validate_customer(payload)
    elif event_type == "LOGIN":
        _validate_customer(payload)
        _require_nonempty_str(payload, "device_id")
        _require_nonempty_str(payload, "geo")
        _require_bool(payload, "success")
    elif event_type == "DEVICE_CHANGE":
        _validate_customer(payload)
        _require_nonempty_str(payload, "old_device_id")
        _require_nonempty_str(payload, "new_device_id")
    elif event_type == "PASSWORD_RESET":
        _validate_customer(payload)
        _require_nonempty_str(payload, "device_id")
        _require_nonempty_str(payload, "method")
    elif event_type == "BENEFICIARY_ADD":
        _validate_customer(payload)
        ben = _require_key(payload, "beneficiary")
        if not isinstance(ben, dict):
            raise ValidationError(400, "INVALID_FIELD")
        _require_nonempty_str(ben, "account_id")
        _require_nonempty_str(ben, "bank")
        _require_nonempty_str(ben, "name")
    elif event_type == "SALARY_CREDIT":
        _validate_customer(payload)
        _require_nonempty_str(payload, "account_id")
        _require_int(payload, "amount", min_val=1)
        _require_nonempty_str(payload, "source")
    elif event_type == "REMITTANCE_IN":
        _validate_customer(payload)
        _require_nonempty_str(payload, "account_id")
        _require_nonempty_str(payload, "source_country")
        _require_int(payload, "amount", min_val=1)
    elif event_type == "BILL_PAY":
        _validate_customer(payload)
        _require_nonempty_str(payload, "account_id")
        _require_int(payload, "amount", min_val=1)
        _require_nonempty_str(payload, "biller_category")
    elif event_type == "MFS_CASHOUT":
        _validate_customer(payload)
        _require_nonempty_str(payload, "account_id")
        _require_int(payload, "amount", min_val=1)
        _require_nonempty_str(payload, "agent_id")
        _require_nonempty_str(payload, "geo")
        if "memo" in payload and payload["memo"] is not None and not isinstance(payload["memo"], str):
            raise ValidationError(400, "INVALID_FIELD")
    elif event_type == "CARD_TXN":
        _validate_customer(payload)
        _require_nonempty_str(payload, "account_id")
        _require_int(payload, "amount", min_val=1)
        _require_nonempty_str(payload, "card_id")
        merchant = _require_key(payload, "merchant")
        if not isinstance(merchant, dict):
            raise ValidationError(400, "INVALID_FIELD")
        _require_nonempty_str(merchant, "id")
        _require_nonempty_str(merchant, "category")
        _require_nonempty_str(merchant, "country")
        entry_mode = _require_str(payload, "entry_mode")
        if entry_mode not in ENTRY_MODES:
            raise ValidationError(400, "INVALID_FIELD")
    elif event_type == "TRANSFER":
        _validate_customer(payload)
        _require_nonempty_str(payload, "account_id")
        _require_int(payload, "amount", min_val=1)
        rail = _require_str(payload, "rail")
        if rail not in RAILS:
            raise ValidationError(400, "INVALID_FIELD")
        _require_nonempty_str(payload, "device_id")
        _require_nonempty_str(payload, "geo")
        cp = _require_key(payload, "counterparty")
        if not isinstance(cp, dict):
            raise ValidationError(400, "INVALID_FIELD")
        _require_nonempty_str(cp, "account_id")
        _require_nonempty_str(cp, "bank")
        _require_nonempty_str(cp, "name")
        if "first_seen" not in cp:
            raise ValidationError(400, "MISSING_FIELD")
        first_seen = cp["first_seen"]
        if first_seen is not None:
            if not isinstance(first_seen, str) or not DATE_RE.match(first_seen):
                raise ValidationError(400, "INVALID_FIELD")
            try:
                date.fromisoformat(first_seen)
            except ValueError as exc:
                raise ValidationError(400, "INVALID_FIELD") from exc
        if "memo" in payload and payload["memo"] is not None and not isinstance(payload["memo"], str):
            raise ValidationError(400, "INVALID_FIELD")

    # Account existence check for money events
    if event_type in MONEY_TYPES and known_accounts is not None:
        acc_id = payload["account_id"]
        if acc_id not in known_accounts:
            raise ValidationError(400, "UNKNOWN_ACCOUNT")
        if event_type == "TRANSFER" and payload["rail"] == "INTERNAL":
            cp_acc = payload["counterparty"]["account_id"]
            if cp_acc not in known_accounts:
                raise ValidationError(400, "UNKNOWN_ACCOUNT")

    return session_id, seq, event_type, ts_dt


def canonical_payload(payload: dict[str, Any]) -> str:
    """Produce a strict canonical string distinguishing bool vs int and key order."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
