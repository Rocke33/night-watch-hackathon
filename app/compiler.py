"""English-to-Rule compiler (deterministic Rule Language §1.7 parser + optional Gemini fallback)."""

from __future__ import annotations

import json
import os
import re
from typing import Any

from app.engine import extract_referenced_facts
from app.models import (
    AGE_BANDS,
    ALL_KNOWN_KEYWORDS,
    CUSTOMER_SEGMENTS,
    DECISIONS,
    ENTRY_MODES,
    EVENT_TYPES,
    FRAUD_REASONS,
    OPERATORS,
    RAILS,
    VERDICTS,
    CompiledOutcome,
    CompiledRule,
    CompiledRuleset,
    is_strict_int,
)


class CompilationError(Exception):
    """Raised when a ruleset cannot be compiled into the rule language."""


# Cache compiled rules by exact rule text so repeated rulesets compile instantly.
_RULE_TEXT_CACHE: dict[str, tuple[dict[str, Any], CompiledOutcome, bool]] = {}

_WORD_NUMS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}


def _validate_ast(node: Any, depth: int = 0) -> None:
    if not isinstance(node, dict) or depth > 12:
        raise CompilationError("Invalid condition AST")
    if "all" in node:
        if not isinstance(node["all"], list):
            raise CompilationError("Invalid all node")
        for c in node["all"]:
            _validate_ast(c, depth + 1)
        return
    if "any" in node:
        if not isinstance(node["any"], list):
            raise CompilationError("Invalid any node")
        for c in node["any"]:
            _validate_ast(c, depth + 1)
        return
    if "not" in node:
        _validate_ast(node["not"], depth + 1)
        return
    if "fact" in node and "op" in node:
        if not isinstance(node["fact"], str) or node["op"] not in OPERATORS:
            raise CompilationError("Invalid leaf node")
        op = node["op"]
        if op != "is_missing" and "value" not in node:
            raise CompilationError("Missing value on leaf node")
        if op in ("in", "not_in", "contains_any") and not isinstance(node.get("value"), list):
            raise CompilationError("List operator requires list value")
        return
    raise CompilationError("Unknown AST node shape")


def _extract_quoted(text: str) -> list[str]:
    """Extract double-quoted string literals in order, handling backslash escapes."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] == '"':
            j = i + 1
            buf: list[str] = []
            while j < n:
                ch = text[j]
                if ch == "\\" and j + 1 < n:
                    buf.append(text[j + 1])
                    j += 2
                elif ch == '"':
                    out.append("".join(buf))
                    i = j
                    break
                else:
                    buf.append(ch)
                    j += 1
            else:
                break
        i += 1
    return out


def _mask_quoted_and_parens(text: str) -> tuple[str, list[str]]:
    """Replace double-quoted strings with placeholders __Q0__, etc. for safe splitting."""
    literals: list[str] = []
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] == '"':
            j = i + 1
            buf: list[str] = []
            while j < n:
                ch = text[j]
                if ch == "\\" and j + 1 < n:
                    buf.append(text[j + 1])
                    j += 2
                elif ch == '"':
                    idx = len(literals)
                    literals.append("".join(buf))
                    out.append(f"__Q{idx}__")
                    i = j + 1
                    break
                else:
                    buf.append(ch)
                    j += 1
            else:
                out.append(text[i:])
                break
        else:
            out.append(text[i])
            i += 1
    return "".join(out), literals


def _unmask(text: str, literals: list[str]) -> str:
    def repl(m: re.Match[str]) -> str:
        idx = int(m.group(1))
        return f'"{literals[idx]}"'

    return re.sub(r"__Q(\d+)__", repl, text)


def _extract_outcome_and_condition(raw_text: str) -> tuple[str, CompiledOutcome, bool]:
    """Parse outcome fields (decision, reason, freeze, stop) and isolate condition text."""
    text = raw_text.strip()
    masked, literals = _mask_quoted_and_parens(text)

    # Extract stop flag from anywhere in the masked text (outside quotes)
    stop: bool | None = None
    if re.search(r"don['’]?t\s+check\s+any\s+further\s+rules|do\s+not\s+check\s+any\s+further\s+rules", masked, re.I):
        stop = True
    elif re.search(r"keep\s+checking\s+the\s+rest", masked, re.I):
        stop = False
    if stop is None:
        raise CompilationError("Missing stop instruction in rule text")

    # Extract decision
    decision: str | None = None
    if re.search(r"\bdecline(?:\s+it)?\b", masked, re.I):
        decision = "DECLINE"
    elif re.search(r"\bhold(?:\s+it)?(?:\s+for\s+the\s+analysts)?\b", masked, re.I):
        decision = "HOLD"
    elif re.search(r"\bapprove(?:\s+it)?\b", masked, re.I):
        decision = "APPROVE"
    if decision is None:
        raise CompilationError("Missing decision in rule text")

    # Extract reason
    reason: str | None = None
    reason_patterns = [
        (r"\baccount\s+takeover\b", "ACCOUNT_TAKEOVER"),
        (r"\bmule\s+activity\b", "MULE_ACTIVITY"),
        (r"\bsocial\s+engineering\s+scam\b", "SOCIAL_ENGINEERING_SCAM"),
        (r"\bcard\s+testing\b", "CARD_TESTING"),
        (r"\bdormant\s+reactivation\b", "DORMANT_REACTIVATION"),
        (r"\bno\s+fraud\s+reason\b", "NONE"),
    ]
    for pat, code in reason_patterns:
        if re.search(pat, masked, re.I):
            reason = code
            break
    if reason is None:
        raise CompilationError("Missing reason in rule text")

    freeze = decision == "DECLINE" and bool(
        re.search(r"\bfreeze\s+the\s+account\b", masked, re.I)
    )

    # Remove trailing stop sentence like "Once that matches, don't check any further rules."
    cond_masked = re.sub(
        r"\.?\s*(?:once\s+(?:that|it)\s+matches\s*,?\s*)?(?:and\s+)?(?:don['’]?t\s+check\s+any\s+further\s+rules|do\s+not\s+check\s+any\s+further\s+rules|keep\s+checking\s+the\s+rest)\.?\s*$",
        "",
        masked,
        flags=re.I,
    ).strip()

    # Case 1: "... , then <outcome>"
    then_match = re.search(
        r",\s*then\s+(?:approve|hold|decline)\b.*$",
        cond_masked,
        flags=re.I,
    )
    if then_match:
        cond_masked = cond_masked[: then_match.start()].strip()
        cond_masked = re.sub(r"^(?:if|when)\s+", "", cond_masked, flags=re.I).strip()
    else:
        # Case 2: "<outcome> when/if <cond>" (comma or period separated) at start
        lead_match = re.match(
            r"^(?:(?:approve|hold|decline)\b[^.]*?)(?:\s+|\.\s*)(?:when|if)\s+(.+)$",
            cond_masked,
            flags=re.I | re.S,
        )
        if lead_match:
            cond_masked = lead_match.group(1).strip()
        else:
            # Case 3: "<cond>. [When that happens / If so / Then,] (approve|hold|decline) ..."
            sent_tail_match = re.search(
                r"\.\s*(?:(?:when\s+that\s+happens|if\s+that\s+happens|if\s+all\s+of\s+(?:those|that)\s+(?:hold|match|apply)|if\s+so|once\s+(?:that|it)\s+matches|then)\s*,?\s*)?(?:approve|hold|decline)\b.*$",
                cond_masked,
                flags=re.I | re.S,
            )
            if sent_tail_match:
                cond_masked = cond_masked[: sent_tail_match.start()].strip()
                cond_masked = re.sub(r"^(?:if|when)\s+", "", cond_masked, flags=re.I).strip()
            else:
                # Case 4: "If/When <cond>, (approve|hold|decline) ..."
                tail_match = re.search(
                    r",\s*(?:approve|hold|decline)\s+(?:it\b)?.*$",
                    cond_masked,
                    flags=re.I,
                )
                if tail_match:
                    cond_masked = cond_masked[: tail_match.start()].strip()
                    cond_masked = re.sub(r"^(?:if|when)\s+", "", cond_masked, flags=re.I).strip()
                else:
                    raise CompilationError("Could not separate condition from outcome")

    cond_masked = cond_masked.rstrip(".").strip()
    cond_text = _unmask(cond_masked, literals)
    return cond_text, CompiledOutcome(decision=decision, reason=reason, freeze=freeze), stop


def _split_top_level(text: str, sep_pattern: str) -> list[str]:
    """Split masked text on sep_pattern only at paren depth 0 and outside quotes."""
    parts: list[str] = []
    depth = 0
    i = 0
    last = 0
    n = len(text)
    regex = re.compile(sep_pattern, re.I)

    while i < n:
        ch = text[i]
        if ch == '"':
            i += 1
            while i < n:
                if text[i] == "\\" and i + 1 < n:
                    i += 2
                elif text[i] == '"':
                    i += 1
                    break
                else:
                    i += 1
            continue
        if ch == "(":
            depth += 1
            i += 1
            continue
        if ch == ")":
            depth = max(0, depth - 1)
            i += 1
            continue
        if depth == 0:
            m = regex.match(text, i)
            if m:
                parts.append(text[last:i].strip())
                i = m.end()
                last = i
                continue
        i += 1

    parts.append(text[last:].strip())
    return [p for p in parts if p]


_NON_LOGICAL_PHRASES = (
    (r"\bmissing\s+or\s+null\b", "missing_OR_null", "missing or null"),
    (r"\bor\s+more\b", "_OR_more", "or more"),
    (r"\bor\s+less\b", "_OR_less", "or less"),
    (r"\band\s+not\s+", "_AND_not ", "and not "),
    (r"\btransfers?\s+or\s+mfs\s+cash-?outs?\b", "transfers_OR_cashouts", "transfers or MFS cash-outs"),
    (r"\btransfers?\s+or\s+logins?\b", "transfers_OR_logins", "transfers or logins"),
    (r"\blogins?\s+or\s+transfers?\b", "logins_OR_transfers", "logins or transfers"),
    (r"\bcard\s+payments?\s+or\s+bill\s+payments?\b", "cards_OR_bills", "card payments or bill payments"),
    (r"\bcity\s+or\s+district\b", "city_OR_district", "city or district"),
)


def _protect_non_logical_phrases(masked: str) -> str:
    """Protect 'or' / 'and' inside known non-boolean phrases before splitting."""
    s = masked
    for pat, token, _ in _NON_LOGICAL_PHRASES:
        s = re.sub(pat, token, s, flags=re.I)
    return s


def _unprotect_phrases(text: str) -> str:
    s = text
    for _, token, replacement in _NON_LOGICAL_PHRASES:
        s = s.replace(token, replacement)
    return s


def _is_bare_list_continuation(prefix: str, rest: str) -> bool:
    """Return True if we are inside a list literal tail and the separator is just separating list items."""
    if not re.search(r"(?:one\s+of|none\s+of|ignoring\s+case)(?:\s+these|\s+the\s+following)?\s*:?[^.]*$", prefix, re.I):
        return False
    # If the text immediately after the comma is a bare literal (quoted string, number, bool, null)
    # up to the next comma or end-of-string (i.e. NOT a new condition clause with a verb/operator),
    # then this comma is separating list items.
    next_seg = rest.split(",", 1)[0].strip()
    if re.fullmatch(
        r"(?:the\s+number\s+-?\d+|the\s+string\s+__Q\d+__|__Q\d+__|-?\d+|true|false|null|[A-Z0-9_+-]+)",
        next_seg,
    ):
        return True
    return False


def _split_list_items_inside_group(body: str) -> list[str]:
    """Split a colon-introduced protected group body like 'A, B, and either C or D' or 'A; B; C'."""
    if ";" in body:
        items = _split_top_level(body, r";\s*(?:and\s+|or\s+)?")
        if len(items) > 1:
            return items
    items: list[str] = []
    depth = 0
    either_depth = 0
    both_depth = 0
    i = 0
    last = 0
    n = len(body)
    while i < n:
        ch = body[i]
        if ch == '"':
            i += 1
            while i < n:
                if body[i] == "\\" and i + 1 < n:
                    i += 2
                elif body[i] == '"':
                    i += 1
                    break
                else:
                    i += 1
            continue
        if ch == "(":
            depth += 1
            i += 1
            continue
        if ch == ")":
            depth = max(0, depth - 1)
            i += 1
            continue
        if depth == 0:
            if re.match(r"\beither\b", body[i:], re.I):
                either_depth += 1
            elif re.match(r"\bboth\b", body[i:], re.I):
                both_depth += 1
            elif either_depth > 0 and re.match(r"\bor\b", body[i:], re.I):
                either_depth -= 1
            elif both_depth > 0 and re.match(r"\band\b", body[i:], re.I):
                both_depth -= 1

            if either_depth == 0 and both_depth == 0:
                m = re.match(r",\s*(?:and\s+|or\s+)?|\s+(?:and|or)\s+", body[i:], re.I)
                if m:
                    prefix = body[last:i]
                    rest = body[m.end() + i :]
                    if not _is_bare_list_continuation(prefix, rest):
                        chunk = prefix.strip()
                        if chunk:
                            items.append(chunk)
                        i += m.end()
                        last = i
                        continue
        i += 1
    tail = body[last:].strip()
    if tail:
        items.append(tail)
    return items


def _parse_condition(raw_cond: str) -> dict[str, Any]:
    cond = raw_cond.strip().rstrip(",").strip()
    if not cond:
        raise CompilationError("Empty condition")

    # Empty list / empty group conventions (§1.7)
    if re.search(r"\ball\s+of\s+an\s+empty\s+list\s+of\s+conditions\b", cond, re.I):
        return {"all": []}
    if re.search(r"\bany\s+(?:one\s+)?of\s+an\s+empty\s+list\s+of\s+conditions\b", cond, re.I):
        return {"any": []}

    # Protect non-logical 'or'/'and' and mask quoted strings
    masked, literals = _mask_quoted_and_parens(cond)
    protected = _protect_non_logical_phrases(masked)

    # 1. Negation over a colon-headed group ("it is not the case that all of these: ...")
    m_not_colon = re.match(
        r"^(?:it\s+is\s+not\s+the\s+case\s+that|not\s+the\s+case\s+that)\s+((?:all\s+of|any\s+(?:one\s+)?of|at\s+least\s+one\s+of|both\s+of|(?:\d+|two|three|four|five|six|seven|eight|nine|ten)\s+things)[^:]*:.+)$",
        protected,
        re.I | re.S,
    )
    if m_not_colon:
        inner = _unmask(_unprotect_phrases(m_not_colon.group(1).strip()), literals)
        return {"not": _parse_condition(inner)}

    # 2. Explicit colon-headed group ("all of these: ...", "any one of these: ...", "three things come together: ...")
    m_all_grp = re.match(
        r"^(?:all\s+of\s+(?:these|the\s+following)|both\s+of\s+these|(?:\d+|two|three|four|five|six|seven|eight|nine|ten)\s+things(?:\s+come\s+together)?)\s*:\s*(.+)$",
        protected,
        re.I | re.S,
    )
    if m_all_grp:
        body_prot = m_all_grp.group(1).strip()
        items = _split_list_items_inside_group(body_prot)
        return {"all": [_parse_condition(_unmask(_unprotect_phrases(item), literals)) for item in items]}

    m_any_grp = re.match(
        r"^(?:any\s+(?:one\s+)?of\s+(?:these|the\s+following)|at\s+least\s+one\s+of\s+these)\s*:\s*(.+)$",
        protected,
        re.I | re.S,
    )
    if m_any_grp:
        body_prot = m_any_grp.group(1).strip()
        items = _split_list_items_inside_group(body_prot)
        return {"any": [_parse_condition(_unmask(_unprotect_phrases(item), literals)) for item in items]}

    # 3. ", and on top of (both|all) of those ..." (handles Night 0 R-1 phrasing)
    on_top_parts = _split_top_level(
        protected,
        r",?\s+and\s+on\s+top\s+of\s+(?:both\s+of\s+those|all\s+of\s+those|that)\s+",
    )
    if len(on_top_parts) > 1:
        children: list[dict[str, Any]] = []
        for part in on_top_parts:
            parsed = _parse_condition(_unmask(_unprotect_phrases(part), literals))
            if "all" in parsed and len(on_top_parts) > 1:
                children.extend(parsed["all"])
            else:
                children.append(parsed)
        return {"all": children}

    # 4. Split top-level 'and' / 'or' respecting 'either ... or ...' and 'both ... and ...'
    and_chunks = _split_respecting_markers(protected, connector="and")
    if len(and_chunks) > 1:
        return {"all": [_parse_condition(_unmask(_unprotect_phrases(c), literals)) for c in and_chunks]}

    or_chunks = _split_respecting_markers(protected, connector="or")
    if len(or_chunks) > 1:
        return {"any": [_parse_condition(_unmask(_unprotect_phrases(c), literals)) for c in or_chunks]}

    # 5. Negation over a single clause or protected both/either group
    m_not = re.match(r"^(?:it\s+is\s+not\s+the\s+case\s+that|not\s+the\s+case\s+that)\s+(.+)$", protected, re.I)
    if m_not:
        inner = _unmask(_unprotect_phrases(m_not.group(1).strip()), literals)
        return {"not": _parse_condition(inner)}

    # 6. Top-level "both A and B" or "either A or B" (when wrapping the whole segment)
    if re.match(r"^either\s+", protected, re.I):
        inner = re.sub(r"^either\s+", "", protected, count=1, flags=re.I)
        or_parts = _split_top_level(inner, r",?\s*\bor\b\s+")
        if len(or_parts) >= 2:
            return {"any": [_parse_condition(_unmask(_unprotect_phrases(p), literals)) for p in or_parts]}

    if re.match(r"^both\s+", protected, re.I):
        inner = re.sub(r"^both\s+", "", protected, count=1, flags=re.I)
        and_parts = _split_top_level(inner, r",?\s*\band\b\s+")
        if len(and_parts) >= 2:
            return {"all": [_parse_condition(_unmask(_unprotect_phrases(p), literals)) for p in and_parts]}

    # 6. Leaf condition!
    return _parse_leaf(_unmask(_unprotect_phrases(protected), literals))


def _split_respecting_markers(text: str, connector: str) -> list[str]:
    """Split on top-level `,? and ` or `,? or ` while keeping either/both & list tails intact."""
    chunks: list[str] = []
    depth = 0
    either_depth = 0
    both_depth = 0
    i = 0
    last = 0
    n = len(text)
    pat = re.compile(rf",?\s*\b{connector}\b\s+", re.I)

    while i < n:
        ch = text[i]
        if ch == '"':
            i += 1
            while i < n:
                if text[i] == "\\" and i + 1 < n:
                    i += 2
                elif text[i] == '"':
                    i += 1
                    break
                else:
                    i += 1
            continue
        if ch == "(":
            depth += 1
            i += 1
            continue
        if ch == ")":
            depth = max(0, depth - 1)
            i += 1
            continue
        if depth == 0:
            if re.match(r"\beither\b", text[i:], re.I):
                either_depth += 1
            elif re.match(r"\bboth\b", text[i:], re.I):
                both_depth += 1
            elif either_depth > 0 and re.match(r"\bor\b", text[i:], re.I):
                either_depth -= 1
                i += 2
                continue
            elif both_depth > 0 and re.match(r"\band\b", text[i:], re.I):
                both_depth -= 1
                i += 3
                continue

            if either_depth == 0 and both_depth == 0:
                m = pat.match(text, i)
                if m:
                    prefix = text[last:i]
                    rest = text[m.end() :]
                    if not _is_bare_list_continuation(prefix, rest):
                        if prefix.strip():
                            chunks.append(prefix.strip())
                        i = m.end()
                        last = i
                        continue
        i += 1

    tail = text[last:].strip()
    if tail:
        chunks.append(tail)
    return chunks


def _parse_typed_literal(raw: str) -> Any:
    """Parse a value literal respecting §1.7 explicit type prefixes, quotes, bool, int, null."""
    s = raw.strip().rstrip(".,").strip()
    m_num = re.match(r"^the\s+number\s+(-?\d+)\b", s, re.I)
    if m_num:
        return int(m_num.group(1))
    m_str = re.match(r'^the\s+string\s+"((?:[^"\\]|\\.)*)"', s, re.I)
    if m_str:
        return m_str.group(1).replace('\\"', '"').replace("\\\\", "\\")
    quoted = _extract_quoted(s)
    if quoted and s.startswith('"'):
        return quoted[0]
    if re.fullmatch(r"true", s, re.I):
        return True
    if re.fullmatch(r"false", s, re.I):
        return False
    if re.fullmatch(r"null", s, re.I):
        return None
    m_int = re.match(r"^(-?\d+)\b", s)
    if m_int:
        return int(m_int.group(1))
    if quoted:
        return quoted[0]
    return _map_enum_literal(s)


def _map_enum_literal(s: str) -> Any:
    low = s.lower().strip()
    for val in RAILS | ENTRY_MODES | VERDICTS | CUSTOMER_SEGMENTS | AGE_BANDS:
        if val.lower() == low:
            return val
    # Plain-word enum mappings from §1.7 / §2
    enum_map = {
        "rtgs": "RTGS",
        "npsb": "NPSB",
        "beftn": "BEFTN",
        "internal": "INTERNAL",
        "online": "ONLINE",
        "pos": "POS",
        "point of sale": "POS",
        "fraud": "FRAUD",
        "legit": "LEGIT",
        "legitimate": "LEGIT",
        "student": "STUDENT",
        "students": "STUDENT",
        "salaried": "SALARIED",
        "business": "BUSINESS",
        "elderly": "ELDERLY",
        "elderly customer": "ELDERLY",
        "elderly customers": "ELDERLY",
        "expat family": "EXPAT_FAMILY",
        "expat_family": "EXPAT_FAMILY",
        "general": "GENERAL",
        "aged 60 or more": "60+",
        "60 or more": "60+",
        "login": "LOGIN",
        "device change": "DEVICE_CHANGE",
        "sim swap": "SIM_SWAP",
        "password reset": "PASSWORD_RESET",
        "beneficiary add": "BENEFICIARY_ADD",
        "transfer": "TRANSFER",
        "mfs cash-out": "MFS_CASHOUT",
        "mfs cashout": "MFS_CASHOUT",
        "card payment": "CARD_TXN",
        "bill payment": "BILL_PAY",
        "salary credit": "SALARY_CREDIT",
        "incoming remittance": "REMITTANCE_IN",
        "analyst verdict": "ANALYST_VERDICT",
    }
    for k, v in enum_map.items():
        if k in low:
            return v
    return s


def _parse_list_values(tail: str) -> list[Any]:
    if re.search(r"\bempty\s+list\b", tail, re.I):
        return []
    # Split on commas outside quotes
    masked, literals = _mask_quoted_and_parens(tail)
    raw_items = [p.strip() for p in masked.split(",") if p.strip()]
    # Also handle "a and b" or "a or b" at end if no commas
    out: list[Any] = []
    for item in raw_items:
        unmasked = _unmask(item, literals).strip()
        if unmasked:
            out.append(_parse_typed_literal(unmasked))
    return out


def _extract_minutes_window(text: str) -> int | None:
    m = re.search(r"\bin\s+the\s+(\d+)\s+minutes?\s+before\b", text, re.I)
    if m:
        return int(m.group(1))
    m = re.search(r"\blast\s+(\d+)\s+minutes?\b", text, re.I)
    if m:
        return int(m.group(1))
    m = re.search(r"\b(\d+)\s+minutes?\s+before\b", text, re.I)
    if m:
        return int(m.group(1))
    return None


def _match_fact_keyword(subject: str) -> str:
    """Link an English fact phrase to its exact Keyword Table entry, or '__unknown__'."""
    s = subject.lower()
    win = _extract_minutes_window(subject)

    # Check explicit unknown / undefined concepts first
    if "risk score" in s or "fraud score" in s:
        return "__unknown__"

    # --- Built-in facts ---
    if "balance" in s and ("spend" in s or "account" in s):
        return "account.balance"
    if "hour" in s and ("dhaka" in s or "clock" in s or "happened" in s or "transaction" in s or "event" in s):
        return "txn.hour"
    if "home" in s and ("geo" in s or "city" in s or "district" in s or "usual" in s) and (
        "same" in s or "matches" in s or "whether" in s or "from" in s or "equals" in s
    ):
        if "customer's usual" in s and "where" not in s and "event" not in s and "made" not in s and "matches" not in s:
            return "event.customer.home_geo"
        return "txn.geo_is_home"
    if "monthly" in s and ("percent" in s or "pct" in s or "%" in s or "ratio" in s or "average monthly outgoing" in s):
        if "customer's average monthly outgoing" in s and "percent" not in s and "pct" not in s and "ratio" not in s:
            return "event.customer.avg_monthly_out"
        return "txn.amount_pct_of_monthly_avg"

    # --- Counterparty built-in facts & fields ---
    if "confirmed" in s and ("fraud" in s or "fraudster" in s):
        return "counterparty.confirmed_fraud"
    if "beneficiary" in s and ("minutes" in s or "since" in s or "added" in s) and ("payee" in s or "counterparty" in s):
        return "counterparty.mins_since_beneficiary_add"
    if ("first paid" in s or "first_seen" in s or "days ago" in s) and ("days" in s or "calendar" in s):
        return "counterparty.first_seen_days"
    if "never paid before" in s or ("payee" in s and "is new" in s) or "whether the payee is new" in s:
        return "counterparty.is_new"

    # --- Features: mins_since_* (note: boundary extraction may have removed "minutes ago") ---
    if "beneficiary" in s and ("payee" in s or "counterparty" in s) and ("add" in s or "saved" in s):
        return "counterparty.mins_since_beneficiary_add"
    if "sim swap" in s or "sim was swapped" in s or "sim card was replaced" in s:
        return "f.mins_since_sim_swap"
    if ("device change" in s or "moved the account from an old device" in s) and "new device" not in s:
        return "f.mins_since_device_change"
    if ("password reset" in s or "password was reset" in s) and "method" not in s:
        return "f.mins_since_reset"
    if ("minutes" in s or "ago" in s or "since" in s or "passed" in s or "latest" in s or "last" in s):
        if ("failed" in s or "fail" in s) and ("log in" in s or "login" in s) and win is None:
            return "f.mins_since_fail"
        if ("log in" in s or "login" in s or "logged in" in s) and "worked" not in s and "succeeded" not in s and win is None:
            return "f.mins_since_login"
        if ("outgoing payment" in s or "transfers, mfs cash-outs, card payments or bill payments" in s) and win is None:
            return "f.mins_since_out"

    # --- Features: latest / previous values ---
    if "latest" in s or "last" in s or "most recent" in s or "previous" in s or "earlier" in s:
        if "memo" in s:
            if "mfs cash-out" in s or "cash-out" in s or "outgoing" in s:
                return "f.last_out_memo"
            return "f.last_memo"
        if "reset" in s and "method" in s:
            return "f.last_reset_method"
        if "new device" in s or ("device" in s and "change" in s):
            return "f.new_device"

    # --- Features: windowed counts / sums / max / distinct ---
    if win is not None:
        # Outgoing payments (4 kinds)
        if ("outgoing payment" in s or ("transfer" in s and "cash-out" in s and "card payment" in s and "bill payment" in s)):
            if "sum" in s or "total" in s:
                if "including" in s or "also counts" in s or "current event" in s:
                    return "f.out_sum_30m_inc" if win == 30 else "__unknown__"
                if win in (15, 30, 60, 90):
                    return f"f.out_sum_{win}m"
                return "__unknown__"
            if win in (10, 15, 20, 25, 30):
                return f"f.out_count_{win}m"
            if win == 60:
                return "f.out_cnt_60m"
            return "__unknown__"

        # Failed logins
        if ("failed" in s or "fail" in s or "success equals false" in s) and ("log in" in s or "login" in s):
            if "same device" in s:
                return "f.dev_fail_30m" if win == 30 else "__unknown__"
            if win == 25:
                return "f.failed_25m"
            if win in (20, 30, 45, 60):
                return f"f.failed_logins_{win}m"
            return "__unknown__"

        # Distinct devices / customers / agents / senders
        if ("different" in s or "distinct" in s or "unique" in s):
            if "agent" in s and win == 90:
                return "f.agents_90m"
            if ("device" in s) and ("customer" in s or "login" in s) and win == 60:
                return "f.devices_60m"
            if ("customer" in s or "people" in s) and ("same device" in s) and win == 60:
                return "f.dev_people_60m"
            if ("account" in s or "sender" in s or "payer" in s) and ("payee" in s or "same payee" in s):
                if win == 15:
                    return "f.senders_15m"
                if win == 30:
                    return "f.cp_senders_30m"
                if win == 60:
                    if "does not count" in s or "earlier" in s and "also counts" not in s:
                        return "f.payers_60m"
                    return "f.senders_to_cp_60m"
                return "__unknown__"
            return "__unknown__"

        # Card features
        if "card" in s:
            if "largest" in s or "maximum" in s or "max" in s:
                if win == 120:
                    return "f.card_max_120m"
                if win == 30:
                    return "f.card_max_30m"
                return "__unknown__"
            if "100" in s or "small" in s:
                return "f.small_card_10m" if win == 10 else "__unknown__"
            if win == 5:
                return "f.card_cnt_5m"
            if win == 10:
                return "f.card_count_10m"
            if win == 15:
                return "f.card_txn_15m"
            if win == 30:
                return "f.card_30m"
            return "__unknown__"

        # MFS cash-out features
        if "cash-out" in s or "cash out" in s or "cashout" in s:
            if "largest" in s or "maximum" in s or "max" in s:
                return "f.cash_max_45m" if win == 45 else "__unknown__"
            if ("10000" in s or "big" in s) and "device" in s:
                return "f.dev_big_60m" if win == 60 else "__unknown__"
            if "same customer" in s:
                return "f.cash_count_60m" if win == 60 else "__unknown__"
            if "same account" in s:
                return "f.cashouts_10m" if win == 10 else "__unknown__"
            return "__unknown__"

        # Bill payments
        if "bill payment" in s:
            return "f.bills_20m" if win == 20 else "__unknown__"

        # Device big
        if "device" in s and ("10000" in s or "at least 10000" in s):
            return "f.dev_big_60m" if win == 60 else "__unknown__"

        # Customer amount 60m
        if ("sum" in s or "total" in s) and "customer" in s and ("transfer" in s or "login" in s):
            return "f.cust_amt_60m" if win == 60 else "__unknown__"

        # Out new sum 90m
        if ("sum" in s or "total" in s) and "transfer" in s and ("never paid" in s or "first_seen" in s or "new payee" in s):
            return "f.out_new_sum_90m" if win == 90 else "__unknown__"

        # Transfer max 60m
        if ("largest" in s or "max" in s) and "transfer" in s:
            return "f.tr_max_60m" if win == 60 else "__unknown__"

        return "__unknown__"

    # --- Event fields (event.*) ---
    if "event type" in s or "kind of event" in s:
        return "event.type"
    if "amount" in s:
        return "event.amount"
    if "account_age" in s or ("opened" in s and "days" in s):
        return "event.customer.account_age_days"
    if "last active" in s or ("active before tonight" in s):
        return "event.customer.last_active_days"
    if "average monthly outgoing" in s:
        return "event.customer.avg_monthly_out"
    if "segment" in s:
        return "event.customer.segment"
    if "age band" in s:
        return "event.customer.age_band"
    if "home" in s and ("city" in s or "district" in s or "geo" in s):
        return "event.customer.home_geo"
    if "customer" in s and ("id" in s or "identifier" in s):
        return "event.customer.id"
    if "rail" in s:
        return "event.rail"
    if "memo" in s:
        return "event.memo"
    if "entry mode" in s or "how the card was used" in s:
        return "event.entry_mode"
    if "merchant" in s:
        if "category" in s or "sells" in s:
            return "event.merchant.category"
        if "country" in s:
            return "event.merchant.country"
        return "event.merchant.id"
    if "biller" in s or "kind of bill" in s:
        return "event.biller_category"
    if "source country" in s or "remittance came from" in s:
        return "event.source_country"
    if "who paid the salary" in s or "salary source" in s:
        return "event.source"
    if "agent" in s:
        return "event.agent_id"
    if "card" in s:
        return "event.card_id"
    if "old device" in s or "before the change" in s:
        return "event.old_device_id"
    if "new device" in s or "after the change" in s:
        return "event.new_device_id"
    if "device" in s:
        return "event.device_id"
    if "reset" in s and "method" in s:
        return "event.method"
    if "beneficiary" in s or "saved payee" in s:
        if "bank" in s:
            return "event.beneficiary.bank"
        if "name" in s:
            return "event.beneficiary.name"
        return "event.beneficiary.account_id"
    if "payee" in s or "counterparty" in s:
        if "bank" in s:
            return "event.counterparty.bank"
        if "name" in s:
            return "event.counterparty.name"
        if "first" in s and "date" in s:
            return "event.counterparty.first_seen"
        return "event.counterparty.account_id"
    if "verdict" in s:
        return "event.verdict"
    if "reference" in s or "ref_seq" in s or "earlier event the verdict is about" in s:
        return "event.ref_seq"
    if "where" in s or "city" in s or "district" in s or "location" in s or "place" in s:
        return "event.geo"
    if "login" in s and ("worked" in s or "succeeded" in s or "success" in s):
        return "event.success"
    if "account" in s:
        return "event.account_id"

    return "__unknown__"


def _parse_leaf(leaf_text: str) -> dict[str, Any]:
    s = leaf_text.strip()
    low = s.lower()

    # 1. Explicit shorthand leaves
    if re.search(r"^(?:it(?:'s| is)\s+a\s+)?transfer\s+to\s+a\s+payee\s+(?:they|this\s+customer)\s+(?:have|has)\s+never\s+paid\s+before$", low):
        return {"fact": "counterparty.is_new", "op": "eq", "value": True}

    if re.search(r"(?:payee|counterparty).*(?:confirmed\s+as\s+a\s+fraudster|confirmed\s+fraud)", low) and not re.search(r"equals|not\s+equal", low):
        return {"fact": "counterparty.confirmed_fraud", "op": "eq", "value": True}

    if re.match(r"^(?:the\s+)?login\s+succeeded$", low) or re.match(r"^(?:the\s+)?login\s+worked$", low):
        return {"fact": "event.success", "op": "eq", "value": True}
    if re.match(r"^(?:the\s+)?login\s+failed$", low):
        return {"fact": "event.success", "op": "eq", "value": False}

    # Shorthand event type: "it is a card payment", "this is a transfer", etc.
    event_shorthands = [
        (r"^(?:it(?:'s| is)|this\s+is)\s+(?:a|an)\s+transfer$", "TRANSFER"),
        (r"^(?:it(?:'s| is)|this\s+is)\s+(?:a|an)\s+mfs\s+cash-?out$", "MFS_CASHOUT"),
        (r"^(?:it(?:'s| is)|this\s+is)\s+(?:a|an)\s+card\s+payment$", "CARD_TXN"),
        (r"^(?:it(?:'s| is)|this\s+is)\s+(?:a|an)\s+bill\s+payment$", "BILL_PAY"),
        (r"^(?:it(?:'s| is)|this\s+is)\s+(?:a|an)\s+login$", "LOGIN"),
    ]
    for pat, ev_type in event_shorthands:
        if re.match(pat, low):
            return {"fact": "event.type", "op": "eq", "value": ev_type}

    # Shorthand enum phrases
    if re.match(r"^(?:it(?:'s| is)\s+)?sent\s+(?:by|over|via)\s+(npsb|beftn|rtgs|internal)$", low):
        rail = re.match(r"^(?:it(?:'s| is)\s+)?sent\s+(?:by|over|via)\s+(npsb|beftn|rtgs|internal)$", low).group(1).upper()
        return {"fact": "event.rail", "op": "eq", "value": rail}
    if re.match(r"^(?:the\s+)?customer\s+is\s+(?:an?\s+)?(student|salaried|business|elderly|expat\s+family|general)(?:\s+customer)?$", low):
        seg = re.match(r"^(?:the\s+)?customer\s+is\s+(?:an?\s+)?(student|salaried|business|elderly|expat\s+family|general)(?:\s+customer)?$", low).group(1)
        return {"fact": "event.customer.segment", "op": "eq", "value": seg.upper().replace(" ", "_")}
    if re.match(r"^(?:the\s+)?customer\s+is\s+aged\s+60\s+or\s+more$", low):
        return {"fact": "event.customer.age_band", "op": "eq", "value": "60+"}
    if re.match(r"^(?:the\s+)?(?:card|payment)\s+was\s+used\s+(online|at\s+a\s+point\s+of\s+sale|pos)$", low):
        mode = "ONLINE" if "online" in low else "POS"
        return {"fact": "event.entry_mode", "op": "eq", "value": mode}

    # 2. is_missing
    m_missing = re.search(r"\b(?:is|are)\s+missing(?:\s+or\s+null)?\s*$", s, re.I)
    if m_missing:
        subj = s[: m_missing.start()].strip()
        return {"fact": _match_fact_keyword(subj), "op": "is_missing", "value": None}

    # 3. contains_any
    m_contains = re.search(
        r"\bcontains\s+any\s+(?:of\s+(?:these|the\s+following))?(?:,\s*ignoring\s+case)?\s*:?\s*(.+)$",
        s,
        re.I,
    )
    if m_contains:
        subj = s[: m_contains.start()].strip()
        tail = m_contains.group(1).strip()
        if re.search(r"\bempty\s+list\b", tail, re.I):
            vals: list[str] = []
        else:
            vals = _extract_quoted(tail)
        return {"fact": _match_fact_keyword(subj), "op": "contains_any", "value": vals}

    # 4. in / not_in
    m_in = re.search(r"\b(?:is|are)\s+(one|none)\s+of(?:\s+(?:these|the\s+following))?\s*:?\s*(.+)$", s, re.I)
    if m_in:
        subj = s[: m_in.start()].strip()
        op = "in" if m_in.group(1).lower() == "one" else "not_in"
        vals_list = _parse_list_values(m_in.group(2).strip())
        return {"fact": _match_fact_keyword(subj), "op": op, "value": vals_list}

    # 5. Numeric boundaries (gte, lte, gt, lt)
    # Pick the rightmost outer comparison so inner filter clauses like
    # "whose amount is at least 10000" (f.dev_big_60m) or "at most 100" (f.small_card_10m)
    # remain intact inside the fact subject.
    unit = r"(?:\s*(?:taka|minutes?|mins?|days?|times?|hours?|%|percent))?"
    ago = r"(?:\s*ago)?"
    boundary_specs = [
        ("lte", rf"(?:(?:is|was)\s+)?(?:no\s+more\s+than|at\s+most)\s+(-?\d+){unit}{ago}(?:\s+before\b.*)?"),
        ("lte", rf"(-?\d+){unit}{ago}\s+or\s+less\b"),
        ("gte", rf"(?:(?:is|was)\s+)?at\s+least\s+(-?\d+){unit}"),
        ("gte", rf"(-?\d+){unit}\s+or\s+more\b"),
        ("gt", rf"\bmore\s+than\s+(-?\d+){unit}"),
        ("lt", rf"\bless\s+than\s+(-?\d+){unit}"),
    ]
    best_match: tuple[int, str, re.Match[str]] | None = None
    for op_name, pat in boundary_specs:
        for m in re.finditer(pat, s, re.I):
            prefix_before = s[: m.start()]
            if re.search(r"\bwhose\s+(?:event\.)?amount\s+(?:(?:is|was)\s+)?$", prefix_before, re.I):
                continue
            if best_match is None or m.start() > best_match[0]:
                best_match = (m.start(), op_name, m)
    if best_match is not None:
        _, op_name, m = best_match
        val = int(m.group(1))
        subj = s[: m.start()] + " " + s[m.end() :]
        return {"fact": _match_fact_keyword(subj), "op": op_name, "value": val}

    # 6. neq: "is not equal to ..." / "is something other than ..."
    m_neq = re.search(r"\b(?:is|are)\s+(?:not\s+equal\s+to|something\s+other\s+than)\s+(.+)$", s, re.I)
    if m_neq:
        subj = s[: m_neq.start()].strip()
        val = _parse_typed_literal(m_neq.group(1))
        return {"fact": _match_fact_keyword(subj), "op": "neq", "value": val}

    # 7. eq: "equals ...", "is equal to ..." first, then rightmost "is ..." / "was ..."
    m_eq_explicit = re.search(r"\b(?:equals|is\s+equal\s+to)\s+(.+)$", s, re.I)
    if m_eq_explicit:
        subj = s[: m_eq_explicit.start()].strip()
        val = _parse_typed_literal(m_eq_explicit.group(1))
        return {"fact": _match_fact_keyword(subj), "op": "eq", "value": val}

    m_eq = re.match(r"^(.+)\s+\b(?:is|was)\s+(.+)$", s, re.I)
    if m_eq:
        subj = m_eq.group(1).strip()
        val = _parse_typed_literal(m_eq.group(2))
        return {"fact": _match_fact_keyword(subj), "op": "eq", "value": val}

    raise CompilationError(f"Could not parse leaf condition: {leaf_text}")


def compile_rule_deterministic(rule_id: str, priority: int, enabled: bool, text: str) -> CompiledRule:
    if text in _RULE_TEXT_CACHE:
        when_ast, outcome, stop = _RULE_TEXT_CACHE[text]
    else:
        cond_text, outcome, stop = _extract_outcome_and_condition(text)
        when_ast = _parse_condition(cond_text)
        _validate_ast(when_ast)
        _RULE_TEXT_CACHE[text] = (when_ast, outcome, stop)

    refs: list[str] = []
    extract_referenced_facts(when_ast, refs)
    return CompiledRule(
        id=rule_id,
        priority=priority,
        enabled=enabled,
        when=when_ast,
        then=outcome,
        stop=stop,
        referenced_facts=tuple(refs),
    )


def _compile_ruleset_with_gemini(rules_payload: dict[str, Any]) -> CompiledRuleset | None:
    """Optional Gemini API compiler when GEMINI_API_KEY is configured."""
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        return None
    try:
        from google import genai
        from google.genai import types
    except Exception:
        return None

    rules_input = rules_payload["rules"]
    if not rules_input:
        return CompiledRuleset(
            version=rules_payload["version"],
            default_decision=rules_payload["default"]["decision"],
            default_reason=rules_payload["default"]["reason"],
            rules=(),
        )

    prompt = (
        "Translate each Night Watch English rule into exact JSON matching the schema:\n"
        '[{"id": str, "when": <condition AST>, "then": {"decision": "APPROVE"|"HOLD"|"DECLINE", '
        '"reason": "ACCOUNT_TAKEOVER"|"MULE_ACTIVITY"|"SOCIAL_ENGINEERING_SCAM"|"CARD_TESTING"|"DORMANT_REACTIVATION"|"NONE", '
        '"freeze": bool}, "stop": bool}]\n\n'
        "Allowed operators: eq, neq, gt, gte, lt, lte, in, not_in, contains_any, is_missing.\n"
        f"Known keywords: {sorted(ALL_KNOWN_KEYWORDS)}\n"
        "If a rule mentions a concept/window not in Known keywords, use fact '__unknown__'.\n"
        f"Rules: {json.dumps(rules_input, ensure_ascii=False)}"
    )
    try:
        client = genai.Client(api_key=api_key)
        model_name = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
        resp = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.0,
            ),
        )
        parsed = json.loads(resp.text)
        if not isinstance(parsed, list) or len(parsed) != len(rules_input):
            return None
        by_id = {item["id"]: item for item in parsed if isinstance(item, dict) and "id" in item}
        compiled_rules: list[CompiledRule] = []
        for raw in rules_input:
            item = by_id.get(raw["id"])
            if not item:
                return None
            when_ast = item["when"]
            _validate_ast(when_ast)
            then = item["then"]
            dec = then["decision"]
            reason = then["reason"]
            if dec not in DECISIONS or reason not in FRAUD_REASONS:
                return None
            freeze = bool(then.get("freeze", False)) if dec == "DECLINE" else False
            stop = bool(item["stop"])
            refs: list[str] = []
            extract_referenced_facts(when_ast, refs)
            outcome = CompiledOutcome(decision=dec, reason=reason, freeze=freeze)
            _RULE_TEXT_CACHE[raw["text"]] = (when_ast, outcome, stop)
            compiled_rules.append(
                CompiledRule(
                    id=raw["id"],
                    priority=raw["priority"],
                    enabled=raw["enabled"],
                    when=when_ast,
                    then=outcome,
                    stop=stop,
                    referenced_facts=tuple(refs),
                )
            )
        return CompiledRuleset(
            version=rules_payload["version"],
            default_decision=rules_payload["default"]["decision"],
            default_reason=rules_payload["default"]["reason"],
            rules=tuple(compiled_rules),
        )
    except Exception:
        return None


def compile_ruleset(rules_payload: dict[str, Any]) -> CompiledRuleset:
    """Compile a ruleset dict into a CompiledRuleset, raising CompilationError on failure."""
    raw_rules = rules_payload["rules"]
    compiled_rules: list[CompiledRule] = []
    uncached_rules: list[dict[str, Any]] = []

    for r in raw_rules:
        try:
            compiled_rules.append(
                compile_rule_deterministic(r["id"], r["priority"], r["enabled"], r["text"])
            )
        except CompilationError:
            uncached_rules.append(r)

    if uncached_rules:
        # Try Gemini fallback if configured for any rule the deterministic parser couldn't parse
        llm_ruleset = _compile_ruleset_with_gemini(rules_payload)
        if llm_ruleset is not None:
            return llm_ruleset
        raise CompilationError("Failed to compile one or more rules")

    return CompiledRuleset(
        version=rules_payload["version"],
        default_decision=rules_payload["default"]["decision"],
        default_reason=rules_payload["default"]["reason"],
        rules=tuple(compiled_rules),
    )


async def prewarm_rules_if_needed(rules_payload: dict[str, Any]) -> None:
    """If Gemini fallback is needed and enabled, warm _RULE_TEXT_CACHE without blocking the event loop."""
    import asyncio

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        return
    needs_llm = False
    for r in rules_payload.get("rules", []):
        if r.get("text") in _RULE_TEXT_CACHE:
            continue
        try:
            compile_rule_deterministic(r["id"], r["priority"], r["enabled"], r["text"])
        except CompilationError:
            needs_llm = True
            break
    if needs_llm:
        await asyncio.to_thread(_compile_ruleset_with_gemini, rules_payload)
