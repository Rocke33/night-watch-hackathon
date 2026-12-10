"""Built-in facts and history feature computation."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

from app.models import (
    DHAKA_TZ,
    EVENT_FIELDS,
    MONEY_OUT_TYPES,
    MONEY_TYPES,
    HistoryEvent,
    is_strict_int,
)

MISSING = object()


def _typed_key(val: Any) -> tuple[type, Any]:
    return (type(val), val)


def get_event_field(payload: dict[str, Any], keyword: str) -> Any:
    """Resolve a documented event.<path> keyword from the current event payload, or MISSING."""
    if keyword not in EVENT_FIELDS:
        return MISSING
    parts = keyword.split(".")[1:]
    cur: Any = payload
    for part in parts:
        if not isinstance(cur, dict) or part not in cur:
            return MISSING
        cur = cur[part]
    if cur is None:
        return MISSING
    return cur


def _extract_event_keys(event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Extract canonical feature lookup keys strictly from documented fields for event_type."""
    cust = payload.get("customer")
    cust_id = cust.get("id") if isinstance(cust, dict) else None
    cp = payload.get("counterparty") if event_type == "TRANSFER" else None
    cp_acc = cp.get("account_id") if isinstance(cp, dict) else None
    return {
        "account_id": payload.get("account_id") if event_type in MONEY_TYPES else None,
        "customer_id": cust_id,
        "card_id": payload.get("card_id") if event_type == "CARD_TXN" else None,
        "device_id": payload.get("device_id") if event_type in ("TRANSFER", "LOGIN", "PASSWORD_RESET") else None,
        "counterparty_account_id": cp_acc,
    }


def make_history_event(seq: int, event_type: str, ts: datetime, payload: dict[str, Any]) -> HistoryEvent:
    keys = _extract_event_keys(event_type, payload)
    amount = payload.get("amount") if event_type in MONEY_TYPES else None
    if not is_strict_int(amount):
        amount = None
    memo_present = (
        event_type in ("TRANSFER", "MFS_CASHOUT")
        and "memo" in payload
        and payload["memo"] is not None
        and isinstance(payload["memo"], str)
    )
    memo_val = payload["memo"] if memo_present else None
    success = payload.get("success") if event_type == "LOGIN" and isinstance(payload.get("success"), bool) else None
    agent_id = payload.get("agent_id") if event_type == "MFS_CASHOUT" and isinstance(payload.get("agent_id"), str) else None
    method = payload.get("method") if event_type == "PASSWORD_RESET" and isinstance(payload.get("method"), str) else None
    new_device_id = (
        payload.get("new_device_id")
        if event_type == "DEVICE_CHANGE" and isinstance(payload.get("new_device_id"), str)
        else None
    )

    cp = payload.get("counterparty")
    cp_first_seen_missing = True
    if isinstance(cp, dict) and cp.get("first_seen") is not None:
        cp_first_seen_missing = False

    return HistoryEvent(
        seq=seq,
        type=event_type,
        ts=ts,
        payload=payload,
        customer_id=keys["customer_id"],
        account_id=keys["account_id"],
        card_id=keys["card_id"],
        device_id=keys["device_id"],
        counterparty_account_id=keys["counterparty_account_id"],
        amount=amount,
        memo=memo_val,
        has_memo=memo_present,
        success=success,
        agent_id=agent_id,
        method=method,
        new_device_id=new_device_id,
        counterparty_first_seen_missing=cp_first_seen_missing,
    )


def compute_builtin_fact(
    name: str,
    *,
    event_type: str,
    ts: datetime,
    payload: dict[str, Any],
    account_balance: int | None,
    confirmed_fraud_payees: set[str],
    last_beneficiary_add_ts: dict[tuple[str, str], datetime],
) -> Any:
    """Compute a built-in fact for the current event, returning MISSING if inapplicable."""
    if name == "account.balance":
        if event_type in MONEY_OUT_TYPES and account_balance is not None:
            return account_balance
        return MISSING

    if name == "txn.hour":
        if event_type in MONEY_OUT_TYPES:
            return ts.astimezone(DHAKA_TZ).hour
        return MISSING

    if name == "txn.geo_is_home":
        if event_type in MONEY_OUT_TYPES and "geo" in payload and payload["geo"] is not None:
            cust = payload.get("customer")
            if isinstance(cust, dict) and cust.get("home_geo") is not None:
                return payload["geo"] == cust["home_geo"]
        return MISSING

    if name == "txn.amount_pct_of_monthly_avg":
        if event_type in MONEY_OUT_TYPES:
            amount = payload.get("amount")
            cust = payload.get("customer")
            if is_strict_int(amount) and isinstance(cust, dict):
                avg_out = cust.get("avg_monthly_out")
                if is_strict_int(avg_out):
                    return (amount * 100) // max(1, avg_out)
        return MISSING

    if name == "counterparty.is_new":
        if event_type == "TRANSFER":
            cp = payload.get("counterparty")
            if isinstance(cp, dict):
                return cp.get("first_seen") is None
        return MISSING

    if name == "counterparty.first_seen_days":
        if event_type == "TRANSFER":
            cp = payload.get("counterparty")
            if isinstance(cp, dict) and isinstance(cp.get("first_seen"), str):
                first_date = date.fromisoformat(cp["first_seen"])
                dhaka_date = ts.astimezone(DHAKA_TZ).date()
                return (dhaka_date - first_date).days
        return MISSING

    if name == "counterparty.confirmed_fraud":
        if event_type == "TRANSFER":
            cp = payload.get("counterparty")
            if isinstance(cp, dict) and isinstance(cp.get("account_id"), str):
                return cp["account_id"] in confirmed_fraud_payees
        return MISSING

    if name == "counterparty.mins_since_beneficiary_add":
        if event_type == "TRANSFER":
            cust = payload.get("customer")
            cp = payload.get("counterparty")
            if (
                isinstance(cust, dict)
                and isinstance(cust.get("id"), str)
                and isinstance(cp, dict)
                and isinstance(cp.get("account_id"), str)
            ):
                add_ts = last_beneficiary_add_ts.get((cust["id"], cp["account_id"]))
                if add_ts is not None:
                    return int((ts - add_ts).total_seconds()) // 60
        return MISSING

    return MISSING


def _in_window(current_ts: datetime, past_ts: datetime, minutes: int) -> bool:
    diff_sec = int((current_ts - past_ts).total_seconds())
    return 0 <= diff_sec <= minutes * 60


def _mins_since(current_ts: datetime, past_ts: datetime) -> int:
    return int((current_ts - past_ts).total_seconds()) // 60


def compute_feature(
    name: str,
    *,
    current_event: HistoryEvent,
    history: list[HistoryEvent],
) -> Any:
    """Compute a feature f.<name> from tonight's history in seq order."""
    ts = current_event.ts
    acc = current_event.account_id
    cust = current_event.customer_id
    card = current_event.card_id
    dev = current_event.device_id
    cp_acc = current_event.counterparty_account_id

    # --- Account-keyed latest / mins_since ---
    if name == "f.last_memo":
        if acc is None:
            return MISSING
        for ev in reversed(history):
            if ev.type == "TRANSFER" and ev.account_id == acc:
                return ev.memo if ev.has_memo else MISSING
        return MISSING

    if name == "f.last_out_memo":
        if acc is None:
            return MISSING
        for ev in reversed(history):
            if ev.type in ("TRANSFER", "MFS_CASHOUT") and ev.account_id == acc:
                return ev.memo if ev.has_memo else MISSING
        return MISSING

    if name == "f.mins_since_out":
        if acc is None:
            return MISSING
        for ev in reversed(history):
            if ev.type in MONEY_OUT_TYPES and ev.account_id == acc:
                return _mins_since(ts, ev.ts)
        return MISSING

    # --- Customer-keyed latest / mins_since ---
    if name == "f.last_reset_method":
        if cust is None:
            return MISSING
        for ev in reversed(history):
            if ev.type == "PASSWORD_RESET" and ev.customer_id == cust:
                return ev.method if ev.method is not None else MISSING
        return MISSING

    if name == "f.new_device":
        if cust is None:
            return MISSING
        for ev in reversed(history):
            if ev.type == "DEVICE_CHANGE" and ev.customer_id == cust:
                return ev.new_device_id if ev.new_device_id is not None else MISSING
        return MISSING

    if name == "f.mins_since_device_change":
        if cust is None:
            return MISSING
        for ev in reversed(history):
            if ev.type == "DEVICE_CHANGE" and ev.customer_id == cust:
                return _mins_since(ts, ev.ts)
        return MISSING

    if name == "f.mins_since_fail":
        if cust is None:
            return MISSING
        for ev in reversed(history):
            if ev.type == "LOGIN" and ev.customer_id == cust and ev.success is False:
                return _mins_since(ts, ev.ts)
        return MISSING

    if name == "f.mins_since_login":
        if cust is None:
            return MISSING
        for ev in reversed(history):
            if ev.type == "LOGIN" and ev.customer_id == cust and ev.success is True:
                return _mins_since(ts, ev.ts)
        return MISSING

    if name == "f.mins_since_reset":
        if cust is None:
            return MISSING
        for ev in reversed(history):
            if ev.type == "PASSWORD_RESET" and ev.customer_id == cust:
                return _mins_since(ts, ev.ts)
        return MISSING

    if name == "f.mins_since_sim_swap":
        if cust is None:
            return MISSING
        for ev in reversed(history):
            if ev.type == "SIM_SWAP" and ev.customer_id == cust:
                return _mins_since(ts, ev.ts)
        return MISSING

    # --- Account-keyed windowed features ---
    if name == "f.agents_90m":
        if acc is None:
            return MISSING
        agents: set[tuple[type, Any]] = set()
        for ev in history:
            if ev.type == "MFS_CASHOUT" and ev.account_id == acc and _in_window(ts, ev.ts, 90):
                if ev.agent_id is not None:
                    agents.add(_typed_key(ev.agent_id))
        if current_event.type == "MFS_CASHOUT" and current_event.agent_id is not None:
            agents.add(_typed_key(current_event.agent_id))
        return len(agents)

    if name == "f.bills_20m":
        if acc is None:
            return MISSING
        return sum(
            1 for ev in history
            if ev.type == "BILL_PAY" and ev.account_id == acc and _in_window(ts, ev.ts, 20)
        )

    if name == "f.cash_max_45m":
        if acc is None:
            return MISSING
        amounts = [
            ev.amount for ev in history
            if ev.type == "MFS_CASHOUT" and ev.account_id == acc and ev.amount is not None and _in_window(ts, ev.ts, 45)
        ]
        return max(amounts) if amounts else MISSING

    if name == "f.cashouts_10m":
        if acc is None:
            return MISSING
        return sum(
            1 for ev in history
            if ev.type == "MFS_CASHOUT" and ev.account_id == acc and _in_window(ts, ev.ts, 10)
        )

    if name == "f.out_cnt_60m":
        if acc is None:
            return MISSING
        return sum(
            1 for ev in history
            if ev.type in MONEY_OUT_TYPES and ev.account_id == acc and _in_window(ts, ev.ts, 60)
        )

    if name.startswith("f.out_count_") and name.endswith("m"):
        try:
            mins = int(name[len("f.out_count_"):-1])
        except ValueError:
            return MISSING
        if mins not in (10, 15, 20, 25, 30):
            return MISSING
        if acc is None:
            return MISSING
        return sum(
            1 for ev in history
            if ev.type in MONEY_OUT_TYPES and ev.account_id == acc and _in_window(ts, ev.ts, mins)
        )

    if name == "f.out_new_sum_90m":
        if acc is None:
            return MISSING
        return sum(
            ev.amount for ev in history
            if (
                ev.type == "TRANSFER"
                and ev.account_id == acc
                and ev.counterparty_first_seen_missing
                and ev.amount is not None
                and _in_window(ts, ev.ts, 90)
            )
        )

    if name == "f.out_sum_30m_inc":
        if acc is None:
            return MISSING
        total = sum(
            ev.amount for ev in history
            if ev.type in MONEY_OUT_TYPES and ev.account_id == acc and ev.amount is not None and _in_window(ts, ev.ts, 30)
        )
        if current_event.type in MONEY_OUT_TYPES and current_event.amount is not None:
            total += current_event.amount
        return total

    if name.startswith("f.out_sum_") and name.endswith("m"):
        try:
            mins = int(name[len("f.out_sum_"):-1])
        except ValueError:
            return MISSING
        if mins not in (15, 30, 60, 90):
            return MISSING
        if acc is None:
            return MISSING
        return sum(
            ev.amount for ev in history
            if ev.type in MONEY_OUT_TYPES and ev.account_id == acc and ev.amount is not None and _in_window(ts, ev.ts, mins)
        )

    if name == "f.tr_max_60m":
        if acc is None:
            return MISSING
        amounts = [
            ev.amount for ev in history
            if ev.type == "TRANSFER" and ev.account_id == acc and ev.amount is not None and _in_window(ts, ev.ts, 60)
        ]
        return max(amounts) if amounts else MISSING

    # --- Card-keyed windowed features ---
    if name in ("f.card_30m", "f.card_cnt_5m", "f.card_count_10m", "f.card_txn_15m"):
        if card is None:
            return MISSING
        win_map = {
            "f.card_30m": 30,
            "f.card_cnt_5m": 5,
            "f.card_count_10m": 10,
            "f.card_txn_15m": 15,
        }
        mins = win_map[name]
        return sum(
            1 for ev in history
            if ev.type == "CARD_TXN" and ev.card_id == card and _in_window(ts, ev.ts, mins)
        )

    if name == "f.card_max_120m":
        if card is None:
            return MISSING
        amounts = [
            ev.amount for ev in history
            if ev.type == "CARD_TXN" and ev.card_id == card and ev.amount is not None and _in_window(ts, ev.ts, 120)
        ]
        if current_event.type == "CARD_TXN" and current_event.amount is not None:
            amounts.append(current_event.amount)
        return max(amounts) if amounts else MISSING

    if name == "f.card_max_30m":
        if card is None:
            return MISSING
        amounts = [
            ev.amount for ev in history
            if ev.type == "CARD_TXN" and ev.card_id == card and ev.amount is not None and _in_window(ts, ev.ts, 30)
        ]
        return max(amounts) if amounts else MISSING

    if name == "f.small_card_10m":
        if card is None:
            return MISSING
        return sum(
            1 for ev in history
            if (
                ev.type == "CARD_TXN"
                and ev.card_id == card
                and ev.amount is not None
                and ev.amount <= 100
                and _in_window(ts, ev.ts, 10)
            )
        )

    # --- Customer-keyed windowed features ---
    if name == "f.cash_count_60m":
        if cust is None:
            return MISSING
        return sum(
            1 for ev in history
            if ev.type == "MFS_CASHOUT" and ev.customer_id == cust and _in_window(ts, ev.ts, 60)
        )

    if name == "f.cust_amt_60m":
        if cust is None:
            return MISSING
        return sum(
            ev.amount for ev in history
            if ev.type in ("TRANSFER", "LOGIN") and ev.customer_id == cust and ev.amount is not None and _in_window(ts, ev.ts, 60)
        )

    if name == "f.devices_60m":
        if cust is None:
            return MISSING
        devs: set[tuple[type, Any]] = set()
        for ev in history:
            if ev.type == "LOGIN" and ev.customer_id == cust and _in_window(ts, ev.ts, 60):
                if ev.device_id is not None:
                    devs.add(_typed_key(ev.device_id))
        return len(devs)

    if name == "f.failed_25m":
        if cust is None:
            return MISSING
        return sum(
            1 for ev in history
            if ev.type == "LOGIN" and ev.customer_id == cust and ev.success is False and _in_window(ts, ev.ts, 25)
        )

    if name.startswith("f.failed_logins_") and name.endswith("m"):
        try:
            mins = int(name[len("f.failed_logins_"):-1])
        except ValueError:
            return MISSING
        if mins not in (20, 30, 45, 60):
            return MISSING
        if cust is None:
            return MISSING
        return sum(
            1 for ev in history
            if ev.type == "LOGIN" and ev.customer_id == cust and ev.success is False and _in_window(ts, ev.ts, mins)
        )

    # --- Device-keyed windowed features ---
    if name == "f.dev_big_60m":
        if dev is None:
            return MISSING
        return sum(
            1 for ev in history
            if (
                ev.type in ("TRANSFER", "MFS_CASHOUT")
                and ev.device_id == dev
                and ev.amount is not None
                and ev.amount >= 10000
                and _in_window(ts, ev.ts, 60)
            )
        )

    if name == "f.dev_fail_30m":
        if dev is None:
            return MISSING
        return sum(
            1 for ev in history
            if ev.type == "LOGIN" and ev.device_id == dev and ev.success is False and _in_window(ts, ev.ts, 30)
        )

    if name == "f.dev_people_60m":
        if dev is None:
            return MISSING
        people: set[tuple[type, Any]] = set()
        for ev in history:
            if ev.type in ("LOGIN", "TRANSFER") and ev.device_id == dev and _in_window(ts, ev.ts, 60):
                if ev.customer_id is not None:
                    people.add(_typed_key(ev.customer_id))
        return len(people)

    # --- Counterparty-keyed windowed features ---
    if name in ("f.cp_senders_30m", "f.senders_15m", "f.senders_to_cp_60m"):
        if cp_acc is None:
            return MISSING
        win_map = {
            "f.cp_senders_30m": 30,
            "f.senders_15m": 15,
            "f.senders_to_cp_60m": 60,
        }
        mins = win_map[name]
        senders: set[tuple[type, Any]] = set()
        for ev in history:
            if ev.type == "TRANSFER" and ev.counterparty_account_id == cp_acc and _in_window(ts, ev.ts, mins):
                if ev.account_id is not None:
                    senders.add(_typed_key(ev.account_id))
        if current_event.type == "TRANSFER" and current_event.account_id is not None:
            senders.add(_typed_key(current_event.account_id))
        return len(senders)

    if name == "f.payers_60m":
        if cp_acc is None:
            return MISSING
        payers: set[tuple[type, Any]] = set()
        for ev in history:
            if ev.type == "TRANSFER" and ev.counterparty_account_id == cp_acc and _in_window(ts, ev.ts, 60):
                if ev.account_id is not None:
                    payers.add(_typed_key(ev.account_id))
        return len(payers)

    return MISSING
