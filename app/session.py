"""Per-session state management, out-of-order sequencing, and decision pipeline."""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any

from app.compiler import CompilationError, compile_ruleset
from app.engine import evaluate_ruleset
from app.features import make_history_event
from app.models import (
    DHAKA_TZ,
    MONEY_IN_TYPES,
    MONEY_OUT_TYPES,
    MONEY_TYPES,
    AccountState,
    CompiledRuleset,
    HistoryEvent,
    HoldRecord,
)
from app.validator import ValidationError, canonical_payload

ACK_BODY: dict[str, Any] = {
    "decision": "ACK",
    "reason_codes": ["NONE"],
    "matched_rules": [],
    "actions": [],
}


class SessionState:
    """Isolated state for a single night (session_id)."""

    def __init__(self, session_id: str, config: dict[str, Any]) -> None:
        self.session_id = session_id
        self.cond = asyncio.Condition()
        self.next_seq: int = 1
        self.hold_capacity_per_hour: int = config["hold_capacity_per_hour"]
        self.gap_timeout_sec: float = config["gap_timeout_ms"] / 1000.0

        self.accounts: dict[str, AccountState] = {
            acc["account_id"]: AccountState(
                account_id=acc["account_id"],
                customer_id=acc["customer_id"],
                balance=acc["balance"],
                frozen=False,
            )
            for acc in config["accounts"]
        }
        self.known_accounts: set[str] = set(self.accounts.keys())

        default_block = config["rules"]["default"]
        self.ruleset = CompiledRuleset(
            version=config["rules"]["version"],
            default_decision=default_block["decision"],
            default_reason=default_block["reason"],
            rules=(),
        )

        # Sequencer & idempotency
        self.stored: dict[int, tuple[str, int, dict[str, Any]]] = {}
        self.pending_futures: dict[int, tuple[str, asyncio.Future[tuple[int, dict[str, Any]]]]] = {}
        self.pending_events: dict[int, tuple[str, datetime, dict[str, Any], str]] = {}
        self.given_up: set[int] = set()
        self.gap_first_seen: dict[int, float] = {}

        # Night bank state
        self.history: list[HistoryEvent] = []
        self.holds: dict[int, HoldRecord] = {}
        self.holds_per_hour: dict[str, int] = {}
        self.confirmed_fraud_payees: set[str] = set()
        self.transfer_payees: dict[int, str] = {}
        self.last_beneficiary_add_ts: dict[tuple[str, str], datetime] = {}

    def _dhaka_hour_key(self, ts: datetime) -> str:
        return ts.astimezone(DHAKA_TZ).strftime("%Y-%m-%dT%H")

    def _process_in_order(
        self,
        seq: int,
        event_type: str,
        ts_dt: datetime,
        payload: dict[str, Any],
        canon: str,
    ) -> tuple[int, dict[str, Any]]:
        """Execute a single event at its exact seq turn and store the result."""
        status = 200
        body: dict[str, Any]

        if event_type == "SESSION_START":
            rules_block = payload["config"]["rules"]
            try:
                self.ruleset = compile_ruleset(rules_block)
                body = dict(ACK_BODY)
            except CompilationError:
                status = 422
                body = {"error": "COMPILATION_FAILED"}

        elif event_type == "RULES_UPDATE":
            rules_block = payload["rules"]
            try:
                self.ruleset = compile_ruleset(rules_block)
                body = dict(ACK_BODY)
            except CompilationError:
                status = 422
                body = {"error": "COMPILATION_FAILED"}

        elif event_type == "SESSION_END":
            body = dict(ACK_BODY)

        elif event_type == "ANALYST_VERDICT":
            ref_seq = payload["ref_seq"]
            verdict = payload["verdict"]
            hold = self.holds.get(ref_seq)
            if hold is not None and hold.status == "OPEN":
                if verdict == "FRAUD":
                    self.accounts[hold.sender_account_id].balance += hold.amount
                    hold.status = "RELEASED"
                else:
                    hold.status = "CAPTURED"
                    if hold.is_internal_transfer and hold.receiver_account_id is not None:
                        self.accounts[hold.receiver_account_id].balance += hold.amount
            if verdict == "FRAUD" and ref_seq in self.transfer_payees:
                self.confirmed_fraud_payees.add(self.transfer_payees[ref_seq])

            self.history.append(make_history_event(seq, event_type, ts_dt, payload))
            body = dict(ACK_BODY)

        elif event_type == "BENEFICIARY_ADD":
            cust_id = payload["customer"]["id"]
            ben_acc = payload["beneficiary"]["account_id"]
            self.last_beneficiary_add_ts[(cust_id, ben_acc)] = ts_dt
            self.history.append(make_history_event(seq, event_type, ts_dt, payload))
            body = dict(ACK_BODY)

        elif event_type in MONEY_IN_TYPES:
            acc_id = payload["account_id"]
            amount = payload["amount"]
            acc = self.accounts[acc_id]
            acc.balance += amount
            self.history.append(make_history_event(seq, event_type, ts_dt, payload))
            body = {
                "decision": "APPROVE",
                "reason_codes": ["NONE"],
                "matched_rules": [],
                "actions": [],
                "balance_after": acc.balance,
                "explanation": f"APPROVE incoming {event_type} of {amount} Taka; balance_after={acc.balance}.",
            }

        elif event_type in MONEY_OUT_TYPES:
            acc_id = payload["account_id"]
            amount = payload["amount"]
            acc = self.accounts[acc_id]
            hist_event = make_history_event(seq, event_type, ts_dt, payload)

            if event_type == "TRANSFER":
                self.transfer_payees[seq] = payload["counterparty"]["account_id"]

            if acc.frozen:
                body = {
                    "decision": "DECLINE",
                    "reason_codes": ["ACCOUNT_FROZEN"],
                    "matched_rules": [],
                    "actions": [],
                    "balance_after": acc.balance,
                    "explanation": f"DECLINE {event_type} of {amount} Taka: account {acc_id} is frozen.",
                }
            elif acc.balance < amount:
                body = {
                    "decision": "DECLINE",
                    "reason_codes": ["INSUFFICIENT_FUNDS"],
                    "matched_rules": [],
                    "actions": [],
                    "balance_after": acc.balance,
                    "explanation": (
                        f"DECLINE {event_type} of {amount} Taka: available balance {acc.balance} is insufficient."
                    ),
                }
            else:
                decision, reason_codes, matched_rules, any_freeze, facts = evaluate_ruleset(
                    self.ruleset,
                    current_event=hist_event,
                    history=self.history,
                    account_balance=acc.balance,
                    confirmed_fraud_payees=self.confirmed_fraud_payees,
                    last_beneficiary_add_ts=self.last_beneficiary_add_ts,
                )

                # Step 5: Hold capacity
                if decision == "HOLD":
                    hour_key = self._dhaka_hour_key(ts_dt)
                    used = self.holds_per_hour.get(hour_key, 0)
                    if used >= self.hold_capacity_per_hour:
                        decision = "APPROVE"
                        reason_codes = ["HOLD_CAPACITY_EXCEEDED"]
                    else:
                        self.holds_per_hour[hour_key] = used + 1

                # Step 6: Freeze
                actions: list[dict[str, str]] = []
                if decision == "DECLINE" and any_freeze:
                    actions = [{"type": "FREEZE", "account_id": acc_id}]
                    acc.frozen = True

                # Step 7: Apply money effect
                if decision == "APPROVE":
                    acc.balance -= amount
                    if event_type == "TRANSFER" and payload["rail"] == "INTERNAL":
                        recv_acc = payload["counterparty"]["account_id"]
                        self.accounts[recv_acc].balance += amount
                elif decision == "HOLD":
                    acc.balance -= amount
                    is_internal = event_type == "TRANSFER" and payload["rail"] == "INTERNAL"
                    recv_acc = payload["counterparty"]["account_id"] if is_internal else None
                    self.holds[seq] = HoldRecord(
                        seq=seq,
                        sender_account_id=acc_id,
                        amount=amount,
                        is_internal_transfer=is_internal,
                        receiver_account_id=recv_acc,
                        status="OPEN",
                    )

                facts_str = ", ".join(
                    f"{k}={'null' if v is None else ('true' if v is True else ('false' if v is False else v))}"
                    for k, v in facts.items()
                )
                matched_str = ", ".join(matched_rules) if matched_rules else "default"
                reasons_str = ", ".join(reason_codes)
                explanation = f"{decision} by {matched_str} ({reasons_str})"
                if facts_str:
                    explanation += f"; facts: {facts_str}."
                else:
                    explanation += "."

                body = {
                    "decision": decision,
                    "reason_codes": reason_codes,
                    "matched_rules": matched_rules,
                    "actions": actions,
                    "balance_after": acc.balance,
                    "facts": facts,
                    "explanation": explanation,
                }

            self.history.append(hist_event)

        else:
            # LOGIN, DEVICE_CHANGE, SIM_SWAP, PASSWORD_RESET
            self.history.append(make_history_event(seq, event_type, ts_dt, payload))
            body = dict(ACK_BODY)

        self.stored[seq] = (canon, status, body)
        self.gap_first_seen.pop(seq, None)
        return status, body

    def _drain_pending(self) -> None:
        """Process any contiguous pending events starting from self.next_seq."""
        while self.next_seq in self.pending_events:
            s = self.next_seq
            ev_type, ts_dt, payload, canon = self.pending_events.pop(s)
            _, fut = self.pending_futures.pop(s)
            res = self._process_in_order(s, ev_type, ts_dt, payload, canon)
            self.next_seq += 1
            if not fut.done():
                fut.set_result(res)

    async def handle_event(
        self,
        seq: int,
        event_type: str,
        ts_dt: datetime,
        payload: dict[str, Any],
    ) -> tuple[int, dict[str, Any]]:
        canon = canonical_payload(payload)
        loop = asyncio.get_running_loop()

        async with self.cond:
            if seq in self.stored:
                prev_canon, status, body = self.stored[seq]
                if prev_canon != canon:
                    raise ValidationError(409, "PAYLOAD_MISMATCH")
                return status, body

            if seq in self.pending_futures:
                prev_canon, fut = self.pending_futures[seq]
                if prev_canon != canon:
                    raise ValidationError(409, "PAYLOAD_MISMATCH")
                # Wait for the already-registered future below
            elif seq < self.next_seq or seq in self.given_up:
                raise ValidationError(409, "STALE_SEQ")
            else:
                # Account check for money events (raises 400 without taking seq turn)
                if event_type in MONEY_TYPES:
                    if payload["account_id"] not in self.known_accounts:
                        raise ValidationError(400, "UNKNOWN_ACCOUNT")
                    if event_type == "TRANSFER" and payload["rail"] == "INTERNAL":
                        if payload["counterparty"]["account_id"] not in self.known_accounts:
                            raise ValidationError(400, "UNKNOWN_ACCOUNT")

                if seq == self.next_seq:
                    res = self._process_in_order(seq, event_type, ts_dt, payload, canon)
                    self.next_seq += 1
                    self._drain_pending()
                    self.cond.notify_all()
                    return res

                # Out-of-order: buffer and wait for earlier seqs (or gap timeout)
                now = loop.time()
                for k in range(self.next_seq, seq):
                    if (
                        k not in self.stored
                        and k not in self.pending_events
                        and k not in self.given_up
                        and k not in self.gap_first_seen
                    ):
                        self.gap_first_seen[k] = now

                fut = loop.create_future()
                self.pending_futures[seq] = (canon, fut)
                self.pending_events[seq] = (event_type, ts_dt, payload, canon)

            # Wait loop for either completion or gap timeout
            while not fut.done():
                now = loop.time()
                # Check if any missing gap slots < seq have timed out
                advanced = False
                while self.next_seq < seq and self.next_seq not in self.pending_events:
                    k = self.next_seq
                    started_at = self.gap_first_seen.get(k)
                    if started_at is None:
                        started_at = now
                        self.gap_first_seen[k] = started_at
                    if now >= started_at + self.gap_timeout_sec:
                        self.given_up.add(k)
                        self.gap_first_seen.pop(k, None)
                        self.next_seq += 1
                        advanced = True
                    else:
                        break

                if advanced:
                    self._drain_pending()
                    self.cond.notify_all()
                    if fut.done():
                        break

                # Compute next earliest gap deadline strictly before seq
                next_deadline: float | None = None
                for k in range(self.next_seq, seq):
                    if k not in self.pending_events and k not in self.stored and k not in self.given_up:
                        started = self.gap_first_seen.get(k, now)
                        dl = started + self.gap_timeout_sec
                        if next_deadline is None or dl < next_deadline:
                            next_deadline = dl

                wait_timeout = 0.05 if next_deadline is None else max(0.001, next_deadline - now)
                try:
                    await asyncio.wait_for(self.cond.wait(), timeout=wait_timeout)
                except asyncio.TimeoutError:
                    pass

            return fut.result()


class SessionManager:
    """Manages isolated SessionState instances across concurrent nights."""

    def __init__(self) -> None:
        self._sessions: dict[str, SessionState] = {}
        self._guard = asyncio.Lock()

    def get_session(self, session_id: str) -> SessionState | None:
        return self._sessions.get(session_id)

    async def get_or_create_session(
        self,
        session_id: str,
        payload: dict[str, Any],
    ) -> SessionState:
        async with self._guard:
            existing = self._sessions.get(session_id)
            if existing is not None:
                return existing
            state = SessionState(session_id, payload["config"])
            self._sessions[session_id] = state
            return state
