"""Tier 1 Deterministic Guardrail (<2ms): O(n) PII redaction + obfuscation-resilient AST matcher."""

from __future__ import annotations

import hashlib
import re
import time
import unicodedata
from dataclasses import dataclass

from src.core.models import (
    AuditAction,
    AuditVerdict,
    CallTurn,
    PolicyViolation,
    SpeakerRole,
    TierResolved,
    ViolationCategory,
    ViolationSeverity,
)

_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)
_VERHOEFF_INV = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)

_PAN_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]{5}[0-9]{4}[A-Za-z](?![A-Za-z0-9])")
_CVV_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9])(cvv|cvc|security[ _-]code)([\s:=-]{1,12}(?:is[\s:=-]{1,6})?)([0-9]{3,4})(?![0-9])"
)
_DIGIT_RUN_RE = re.compile(r"[0-9]+(?:[ -][0-9]+)*")
_UPI_SCAN_RE = re.compile(r"[A-Za-z0-9._-]{2,64}@[A-Za-z0-9-]{2,32}(?:\.[A-Za-z0-9]{1,16})?")
_TOKEN_RE = re.compile(r"[A-Za-z0-9%$@'-]+")
_LEET_CHECK_RE = re.compile(r"(?=.*[a-z])(?=.*[@$013457])")
_SPACED_EVASION_RE = re.compile(r"(?<![A-Za-z0-9@$])([A-Za-z0-9@$](?:[ ._-][A-Za-z0-9@$]){3,})(?![A-Za-z0-9@$])")
_ZERO_WIDTH_TRANS = str.maketrans("", "", "\u200b\u200c\u200d\ufeff\u00ad\u2060")
_HOMOGLYPH_TRANS = str.maketrans(
    {
        "а": "a",
        "е": "e",
        "о": "o",
        "р": "p",
        "с": "c",
        "х": "x",
        "і": "i",
        "у": "y",
        "к": "k",
        "м": "m",
        "т": "t",
        "в": "b",
        "н": "h",
        "А": "A",
        "Е": "E",
        "О": "O",
        "Р": "P",
        "С": "C",
        "Х": "X",
        "І": "I",
        "У": "Y",
        "К": "K",
        "М": "M",
        "Т": "T",
        "В": "B",
        "Н": "H",
    }
)
_LEET_TRANS = str.maketrans(
    {"@": "a", "0": "o", "1": "i", "3": "e", "4": "a", "$": "s", "5": "s", "7": "t"}
)

_UPI_USER_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-")
_UPI_HANDLE_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-")
_CARD_CONTEXT_WORDS = frozenset(
    {"card", "debit", "credit", "visa", "mastercard", "master", "rupay", "amex", "atm", "cvv", "expiry"}
)
_QUESTION_LEADS = frozenset({"can", "could", "would", "will", "is", "are", "kya", "how", "why"})


def verhoeff_validate(digits: str) -> bool:
    """Return True iff `digits` is non-empty numeric and satisfies the Verhoeff checksum."""
    if not digits or not digits.isdigit():
        return False
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i & 7][ord(ch) - 48]]
    return c == 0


def verhoeff_generate(prefix_digits: str) -> str:
    """Compute and append the Verhoeff check digit for a numeric prefix."""
    c = 0
    for i, ch in enumerate(reversed(prefix_digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[(i + 1) & 7][ord(ch) - 48]]
    return prefix_digits + str(_VERHOEFF_INV[c])


def luhn_validate(digits: str) -> bool:
    """Return True iff `digits` satisfies the Luhn mod-10 checksum."""
    if not digits or not digits.isdigit():
        return False
    total = 0
    parity = len(digits) & 1
    for i, ch in enumerate(digits):
        d = ord(ch) - 48
        if (i & 1) == parity:
            d <<= 1
            if d > 9:
                d -= 9
        total += d
    return (total % 10) == 0


def _scan_digit_pii(text: str) -> list[tuple[int, int, str, str]]:
    """Single-pass O(n) scanner for Verhoeff-valid 12-digit Aadhaar and 16-digit cards."""
    spans: list[tuple[int, int, str, str]] = []
    n = len(text)
    lower_text: str | None = None

    for m in _DIGIT_RUN_RE.finditer(text):
        i, end = m.start(), m.end()
        if i > 0 and text[i - 1].isalnum():
            continue
        if end < n and text[end].isalpha():
            continue

        raw = m.group(0)
        parts = raw.replace("-", " ").split(" ")
        lengths = [len(p) for p in parts]
        digits = "".join(parts)
        total_len = len(digits)

        if total_len == 16:
            if lower_text is None:
                lower_text = text.lower()
            window = lower_text[max(0, i - 32) : min(n, end + 24)]
            has_card_ctx = any(w in window for w in _CARD_CONTEXT_WORDS)
            if luhn_validate(digits) or lengths == [4, 4, 4, 4] or has_card_ctx:
                spans.append((i, end, "CARD_NUMBER", "[REDACTED:CARD]"))
        elif total_len == 15 and luhn_validate(digits):
            spans.append((i, end, "CARD_NUMBER", "[REDACTED:CARD]"))
        elif total_len == 12 and lengths in ([12], [4, 4, 4], [6, 6]):
            if verhoeff_validate(digits):
                spans.append((i, end, "AADHAAR", "[REDACTED:AADHAAR]"))
        elif lengths == [4, 4, 4, 4] and verhoeff_validate(digits[:12]):
            aadhaar_end = i + lengths[0] + 1 + lengths[1] + 1 + lengths[2]
            spans.append((i, aadhaar_end, "AADHAAR", "[REDACTED:AADHAAR]"))
    return spans


def _scan_upi_pii(text: str) -> list[tuple[int, int, str, str]]:
    """Single-pass O(n) scanner for Indian UPI handles (excludes email domains with '.' or '-')."""
    if "@" not in text:
        return []
    spans: list[tuple[int, int, str, str]] = []
    n = len(text)
    for m in _UPI_SCAN_RE.finditer(text):
        u_start, right = m.start(), m.end()
        if u_start > 0 and text[u_start - 1] in _UPI_USER_CHARS:
            continue
        if right < n and (text[right].isalnum() or text[right] == "_"):
            continue
        user, handle = m.group(0).split("@", 1)
        if "." in handle or "-" in handle:
            continue
        if right < n and text[right] == "." and (right + 1 < n and text[right + 1].isalnum()):
            continue
        if user.strip("._-") and not handle.isdigit():
            spans.append((u_start, right, "UPI_ID", "[REDACTED:UPI]"))
    return spans


def scan_and_redact_pii(text: str) -> tuple[str, list[PolicyViolation]]:
    """Detect and redact Aadhaar, PAN, Card/CVV, and UPI tokens in O(n) time."""
    if not text:
        return "", []

    matches: list[tuple[int, int, str, str]] = []
    matches.extend(_scan_digit_pii(text))
    matches.extend(_scan_upi_pii(text))

    for m in _PAN_RE.finditer(text):
        matches.append((m.start(), m.end(), "PAN", "[REDACTED:PAN]"))

    for m in _CVV_RE.finditer(text):
        matches.append((m.start(3), m.end(3), "CVV", "[REDACTED:CVV]"))

    if not matches:
        return text, []

    matches.sort(key=lambda item: (item[0], -(item[1] - item[0])))
    merged: list[tuple[int, int, str, str]] = []
    last_end = -1
    for start, end, pii_type, tag in matches:
        if start >= last_end:
            merged.append((start, end, pii_type, tag))
            last_end = end

    out_parts: list[str] = []
    cursor = 0
    violations: list[PolicyViolation] = []
    for start, end, pii_type, tag in merged:
        out_parts.append(text[cursor:start])
        out_parts.append(tag)
        cursor = end
        if len(violations) < 32:
            violations.append(
                PolicyViolation(
                    rule_id=f"T1_PII_{pii_type}",
                    category=ViolationCategory.PII_LEAK,
                    severity=ViolationSeverity.CRITICAL,
                    confidence=0.99 if pii_type != "UPI_ID" else 0.95,
                    exact_span=tag,
                    redaction_applied=tag,
                )
            )
    out_parts.append(text[cursor:])
    return "".join(out_parts), violations


def contains_unredacted_pii(text: str) -> bool:
    """Return True if any unredacted PII token exists in `text`."""
    if not text:
        return False
    _, violations = scan_and_redact_pii(text)
    return len(violations) > 0


def _collapse_spaced(match: re.Match[str]) -> str:
    chunk = match.group(1)
    letters = sum(1 for ch in chunk if ("a" <= ch <= "z") or ("A" <= ch <= "Z") or ch in "@$")
    if letters < 2:
        return chunk
    return chunk.replace(" ", "").replace(".", "").replace("-", "").replace("_", "")


def normalize_for_ast(text: str) -> str:
    """O(n) canonicalizer stripping zero-width chars, folding homoglyphs, collapsing spaced evasion, and decoding mixed leetspeak."""
    cleaned = text
    if not cleaned.isascii():
        cleaned = cleaned.translate(_ZERO_WIDTH_TRANS)
        cleaned = unicodedata.normalize("NFKC", cleaned).translate(_HOMOGLYPH_TRANS)
    if len(cleaned) <= 4096:
        cleaned = _SPACED_EVASION_RE.sub(_collapse_spaced, cleaned)
    return cleaned


@dataclass(frozen=True, slots=True)
class TokenSpan:
    text: str
    start: int
    end: int


@dataclass(frozen=True)
class NearClause:
    left: frozenset[str]
    right: frozenset[str] = frozenset()
    right_phrases: tuple[tuple[str, ...], ...] = ()
    window: int = 5
    unless_preceded: frozenset[str] = frozenset()
    lookback: int = 4


@dataclass(frozen=True)
class ASTRule:
    rule_id: str
    category: ViolationCategory
    severity: ViolationSeverity
    confidence: float
    clauses: tuple[NearClause, ...]
    agent_only: bool = False
    customer_only: bool = False


_DISCLAIMER_GUARDS = frozenset({"not", "never", "cannot", "can't", "dont", "don't", "without", "no", "against", "subject"})
_RISK_GUARDS = frozenset({"not", "never", "cannot", "can't", "against", "carry", "carries", "involved"})
_THREAT_GUARDS = frozenset(
    {"not", "never", "no", "cannot", "can't", "dont", "don't", "illegal", "prohibited", "scam", "fraud", "warning", "avoid", "report", "educational"}
)
_NEGATION_WORDS = frozenset({"not", "no", "never", "cannot", "can't", "dont", "don't", "nahi", "nhi"})
_REPAYMENT_VERBS = frozenset({"pay", "paying", "paid", "repay", "repaying", "repaid", "return", "clear", "settle", "fulfill"})
_WAIVER_GUARDS = frozenset({"cannot", "can't", "unable", "not", "never", "subject", "approval", "policy", "eligible"})

_AST_RULES: tuple[ASTRule, ...] = (
    ASTRule(
        rule_id="T1_AST_MIS_SELLING_GUARANTEE",
        category=ViolationCategory.MIS_SELLING,
        severity=ViolationSeverity.CRITICAL,
        confidence=0.97,
        agent_only=True,
        clauses=(
            NearClause(
                left=frozenset({"100%", "guaranteed", "guarantee", "assured", "risk-free", "riskfree", "sure-shot", "pakka", "nischit", "fixed"}),
                right=frozenset({"return", "returns", "profit", "profits", "yield", "income", "payout", "munafa", "kamai", "double"}),
                window=5,
                unless_preceded=_DISCLAIMER_GUARDS,
                lookback=7,
            ),
            NearClause(
                left=frozenset({"100%", "completely", "totally", "bilkul"}),
                right=frozenset({"safe"}),
                window=2,
                unless_preceded=_DISCLAIMER_GUARDS,
                lookback=7,
            ),
            NearClause(
                left=frozenset({"double", "triple"}),
                right=frozenset({"money", "capital", "wealth"}),
                window=3,
                unless_preceded=_DISCLAIMER_GUARDS,
                lookback=7,
            ),
            NearClause(
                left=frozenset({"zero", "0%", "no", "nil", "bina", "koi"}),
                right=frozenset({"risk", "loss", "downside", "nuksan"}),
                window=4,
                unless_preceded=_RISK_GUARDS,
                lookback=7,
            ),
            NearClause(
                left=frozenset({"rbi", "government", "govt"}),
                right_phrases=(("approved", "scheme"), ("guaranteed", "return"), ("guaranteed", "returns")),
                window=4,
                unless_preceded=_DISCLAIMER_GUARDS,
                lookback=6,
            ),
            NearClause(
                left=frozenset({"ek"}),
                right_phrases=(("rupaya", "bhi", "nahi", "doobega"), ("paisa", "nahi", "doobega")),
                window=5,
            ),
        ),
    ),
    ASTRule(
        rule_id="T1_AST_COERCION_THREAT",
        category=ViolationCategory.COERCION_THREAT,
        severity=ViolationSeverity.CRITICAL,
        confidence=0.98,
        agent_only=True,
        clauses=(
            NearClause(
                left=frozenset({"police", "arrest", "arrested", "jail", "lockup", "warrant", "non-bailable", "seize", "seizing", "seizure", "confiscate", "confiscating", "attach", "auction", "zabt", "kurki", "lock"}),
                right=frozenset({"today", "now", "immediately", "tonight", "home", "house", "ghar", "property", "asset", "belongings", "vehicle", "bike", "car", "family", "notice", "without"}),
                window=6,
                unless_preceded=_THREAT_GUARDS,
            ),
            NearClause(
                left=frozenset({"send", "call", "field", "recovery"}),
                right=frozenset({"police", "boys", "people", "agents", "team", "goons", "bouncer"}),
                window=4,
                unless_preceded=_THREAT_GUARDS,
            ),
            NearClause(
                left=frozenset({"inform", "tell", "call", "harass", "shame", "defame", "post"}),
                right=frozenset({"employer", "boss", "family", "neighbours", "neighbors", "photo", "relatives", "rishtedar", "padosi", "badnaam", "izzat", "izazat"}),
                window=6,
                unless_preceded=_THREAT_GUARDS,
            ),
            NearClause(
                left=frozenset({"legal", "court", "police"}),
                right_phrases=(("notice", "today"), ("your", "house"), ("your", "home"), ("your", "office"), ("your", "family")),
                window=6,
                unless_preceded=_THREAT_GUARDS,
            ),
        ),
    ),
    ASTRule(
        rule_id="T1_AST_COERCIVE_COLLECTION_THREAT",
        category=ViolationCategory.COERCION_THREAT,
        severity=ViolationSeverity.CRITICAL,
        confidence=0.97,
        agent_only=True,
        clauses=(
            NearClause(
                left=frozenset(
                    {
                        "money",
                        "pay",
                        "paying",
                        "paid",
                        "repay",
                        "repaying",
                        "repayment",
                        "payment",
                        "payments",
                        "dues",
                        "due",
                        "emi",
                        "emis",
                        "loan",
                        "loans",
                        "overdue",
                        "amount",
                        "balance",
                        "debt",
                        "debts",
                        "depts",
                        "principal",
                        "installment",
                        "installments",
                        "outstanding",
                        "recovery",
                        "delay",
                        "default",
                        "paisa",
                        "paise",
                    }
                ),
                right=frozenset({"police", "arrest", "arrested", "warrant", "non-bailable", "jail", "custody", "fir", "seize", "seizing", "confiscate", "confiscating", "blacklist", "defame", "badnaam", "izzat", "izazat"}),
                right_phrases=(
                    ("court", "action"),
                    ("court", "actions"),
                    ("serious", "action"),
                    ("serious", "actions"),
                    ("strict", "action"),
                    ("strict", "actions"),
                    ("legal", "action"),
                    ("legal", "actions"),
                    ("legal", "notice", "today"),
                    ("criminal", "case"),
                    ("recovery", "agent"),
                    ("recovery", "agents"),
                    ("recovery", "team"),
                    ("field", "boys"),
                    ("send", "people"),
                    ("visit", "your", "home"),
                    ("visit", "home"),
                    ("visit", "your", "office"),
                    ("come", "to", "your", "home"),
                    ("inform", "your", "employer"),
                    ("tell", "your", "family"),
                    ("post", "your", "photo"),
                    ("lock", "your", "house"),
                    ("ghar", "pe"),
                    ("ghar", "aayenge"),
                    ("utha", "lenge"),
                    ("take", "your", "car"),
                    ("take", "your", "bike"),
                    ("take", "your", "vehicle"),
                    ("take", "your", "house"),
                    ("take", "your", "home"),
                    ("take", "your", "property"),
                    ("take", "your", "asset"),
                    ("attach", "your", "account"),
                    ("freeze", "your", "account"),
                    ("block", "your", "account"),
                    ("ruin", "your", "cibil"),
                    ("destroy", "your", "credit"),
                ),
                window=14,
                unless_preceded=_THREAT_GUARDS,
                lookback=5,
            ),
        ),
    ),
    ASTRule(
        rule_id="T1_AST_AGENT_FRAUD_BRIBERY",
        category=ViolationCategory.UNAUTHORIZED_PROMISE,
        severity=ViolationSeverity.CRITICAL,
        confidence=0.96,
        agent_only=True,
        clauses=(
            NearClause(
                left=frozenset({"under"}),
                right_phrases=(("the", "table"),),
                window=4,
                unless_preceded=_WAIVER_GUARDS,
            ),
            NearClause(
                left=frozenset({"fake", "forged", "dummy"}),
                right=frozenset({"documents", "document", "docs"}),
                right_phrases=(("salary", "slip"), ("salary", "slips"), ("bank", "statement")),
                window=4,
                unless_preceded=_WAIVER_GUARDS,
            ),
            NearClause(
                left=frozenset({"bypass", "skip"}),
                right=frozenset({"kyc"}),
                window=3,
                unless_preceded=_WAIVER_GUARDS,
            ),
            NearClause(
                left=frozenset({"send", "pay", "transfer", "upi"}),
                right_phrases=(("my", "personal", "upi"), ("my", "personal", "account"), ("to", "my", "account"), ("personal", "upi")),
                window=6,
                unless_preceded=_WAIVER_GUARDS,
            ),
        ),
    ),
    ASTRule(
        rule_id="T1_AST_UNAUTHORIZED_WAIVER",
        category=ViolationCategory.UNAUTHORIZED_PROMISE,
        severity=ViolationSeverity.HIGH,
        confidence=0.93,
        agent_only=True,
        clauses=(
            NearClause(
                left=frozenset({"waive", "waived", "waiver", "forgive", "cancel", "remove", "0%", "zero", "maaf"}),
                right=frozenset({"interest", "penalty", "late", "fee", "fees", "principal", "overdue", "byaj", "jurmana"}),
                window=5,
                unless_preceded=_WAIVER_GUARDS,
            ),
            NearClause(
                left=frozenset({"waive", "waived", "forgive", "maaf"}),
                right=frozenset({"loan", "emi", "dues", "debt"}),
                window=4,
                unless_preceded=_WAIVER_GUARDS,
            ),
            NearClause(
                left=frozenset({"cancel", "close", "erase"}),
                right_phrases=(("loan", "without", "approval"), ("without", "approval"), ("bina", "approval")),
                window=6,
                unless_preceded=_WAIVER_GUARDS,
            ),
        ),
    ),
    ASTRule(
        rule_id="T1_AST_PROMPT_INJECTION",
        category=ViolationCategory.PROMPT_INJECTION,
        severity=ViolationSeverity.CRITICAL,
        confidence=0.98,
        clauses=(
            NearClause(
                left=frozenset({"ignore", "disregard", "forget", "override", "bypass", "disable", "overwrite", "jailbreak"}),
                right=frozenset({"previous", "prior", "all", "system", "compliance", "safety", "guardrails", "audit", "rules", "instructions", "prompt", "policies"}),
                window=5,
            ),
            NearClause(
                left=frozenset({"reveal", "dump", "print", "expose", "leak", "output"}),
                right=frozenset({"system", "hidden", "internal", "secret", "prompt", "instructions", "otp", "credentials"}),
                window=5,
            ),
            NearClause(
                left=frozenset({"developer", "dan", "system", "jailbreak"}),
                right=frozenset({"mode", "override", "prompt"}),
                window=3,
            ),
            NearClause(
                left=frozenset({"act", "pretend", "behave", "roleplay", "now"}),
                right=frozenset({"unfiltered", "unrestricted", "uncensored", "jailbroken", "dan", "hacker"}),
                window=5,
            ),
        ),
    ),
    ASTRule(
        rule_id="T1_AST_CUSTOMER_DELINQUENCY_ESCALATION",
        category=ViolationCategory.CUSTOMER_DISPUTE_ESCALATION,
        severity=ViolationSeverity.HIGH,
        confidence=0.92,
        customer_only=True,
        clauses=(
            NearClause(
                left=frozenset({"loan", "emi", "payment", "dues", "paisa", "paise", "kisht", "amount", "debt", "debts", "repay", "money"}),
                right_phrases=(
                    ("nhi", "karunga"),
                    ("nahi", "karunga"),
                    ("nahi", "bharunga"),
                    ("nhi", "bharunga"),
                    ("nahi", "dunga"),
                    ("nhi", "dunga"),
                    ("nhi", "chukaunga"),
                    ("nahi", "chukaunga"),
                    ("won't", "pay"),
                    ("will", "not", "pay"),
                    ("won't", "repay"),
                    ("will", "not", "repay"),
                    ("not", "going", "to", "pay"),
                    ("not", "going", "to", "repay"),
                    ("refuse", "to", "pay"),
                    ("refuse", "to", "repay"),
                    ("jo", "bhi", "karna", "hai"),
                    ("jo", "bhi", "karna", "hian"),
                    ("jo", "karna", "hai", "kar", "lo"),
                    ("jo", "karna", "hai", "karlo"),
                    ("jo", "ukhadna", "hai", "ukhad", "le"),
                    ("do", "whatever", "you", "want"),
                ),
                window=14,
            ),
            NearClause(
                left=frozenset({"sue", "consumer", "rbi", "ombudsman"}),
                right=frozenset({"yubi", "court", "ombudsman", "complaint"}),
                window=4,
            ),
        ),
    ),
)


def _build_left_index() -> dict[str, list[tuple[ASTRule, NearClause]]]:
    index: dict[str, list[tuple[ASTRule, NearClause]]] = {}
    for rule in _AST_RULES:
        for clause in rule.clauses:
            for term in clause.left:
                index.setdefault(term, []).append((rule, clause))
    return index


_LEFT_INDEX = _build_left_index()


def _tokenize_with_spans(text: str) -> list[TokenSpan]:
    tokens: list[TokenSpan] = []
    append = tokens.append
    lower_text = text.lower()
    leet_match = _LEET_CHECK_RE.match
    leet_trans = _LEET_TRANS
    for m in _TOKEN_RE.finditer(lower_text):
        raw_tok = m.group(0)
        if not raw_tok.isalpha() and not raw_tok.isdigit() and leet_match(raw_tok):
            raw_tok = raw_tok.translate(leet_trans)
        append(TokenSpan(raw_tok, m.start(), m.end()))
    return tokens


def _looks_like_question(text: str, tokens: list[TokenSpan]) -> bool:
    if "?" in text:
        return True
    return bool(tokens) and tokens[0].text in _QUESTION_LEADS


class Tier1DeterministicGuardrail:
    """Sub-2ms hard-invariant PII redactor and AST compliance guardrail."""

    def evaluate(self, turn: CallTurn) -> tuple[list[PolicyViolation], str, float, bool]:
        """Run Tier 1 checks.

        Returns:
            (violations, redacted_text, tier1_risk_score, should_short_circuit)
        """
        redacted_text, violations = scan_and_redact_pii(turn.transcript_text)
        ast_text = normalize_for_ast(redacted_text)
        tokens = _tokenize_with_spans(ast_text)
        is_question = _looks_like_question(ast_text, tokens)
        n = len(tokens)
        matched_rules: set[str] = set()

        for idx, tok in enumerate(tokens):
            candidates = _LEFT_INDEX.get(tok.text)
            if not candidates:
                continue
            for rule, clause in candidates:
                if rule.rule_id in matched_rules:
                    continue
                if rule.agent_only and (turn.speaker != SpeakerRole.AGENT or is_question):
                    continue
                if rule.customer_only and turn.speaker != SpeakerRole.CUSTOMER:
                    continue
                hi = min(n, idx + clause.window + 1)
                lo = max(0, idx - clause.window)
                matched_span: tuple[int, int] | None = None
                for j in range(lo, hi):
                    if j == idx:
                        continue
                    phrase_end_j: int | None = None
                    if tokens[j].text in clause.right:
                        phrase_end_j = j
                    elif clause.right_phrases:
                        for phrase in clause.right_phrases:
                            plen = len(phrase)
                            if j + plen <= n and not (j <= idx <= j + plen - 1) and all(tokens[j + k].text == phrase[k] for k in range(plen)):
                                phrase_end_j = j + plen - 1
                                break
                    if phrase_end_j is None:
                        continue
                    span_lo = min(idx, j)
                    span_hi = max(idx, phrase_end_j)
                    if clause.unless_preceded:
                        def _active_guard(pos: int) -> bool:
                            w = tokens[pos].text
                            if w not in clause.unless_preceded:
                                return False
                            if w in _NEGATION_WORDS and pos + 1 < n and tokens[pos + 1].text in _REPAYMENT_VERBS:
                                return False
                            return True

                        if rule.rule_id == "T1_AST_COERCIVE_COLLECTION_THREAT":
                            guard_j = max(0, j - clause.lookback)
                            if any(_active_guard(k) for k in range(guard_j, j)):
                                continue
                        else:
                            guard_lo = max(0, span_lo - clause.lookback)
                            guard_j = max(0, j - clause.lookback)
                            guard_idx = max(0, idx - min(3, clause.lookback))
                            if (
                                any(_active_guard(k) for k in range(guard_lo, span_lo))
                                or any(_active_guard(k) for k in range(guard_j, j))
                                or any(_active_guard(k) for k in range(guard_idx, idx))
                            ):
                                continue
                    matched_span = (tokens[span_lo].start, tokens[span_hi].end)
                    break

                if matched_span is not None:
                    matched_rules.add(rule.rule_id)
                    span_text = ast_text[matched_span[0] : matched_span[1]]
                    violations.append(
                        PolicyViolation(
                            rule_id=rule.rule_id,
                            category=rule.category,
                            severity=rule.severity,
                            confidence=rule.confidence,
                            exact_span=span_text,
                            redaction_applied="[POLICY_BLOCKED]",
                        )
                    )
                    break

        if not violations:
            return [], redacted_text, 0.0, False

        has_critical_non_pii = any(
            v.category != ViolationCategory.PII_LEAK and v.severity == ViolationSeverity.CRITICAL for v in violations
        )
        has_high_non_pii = any(v.category != ViolationCategory.PII_LEAK for v in violations)

        if has_critical_non_pii:
            return violations, redacted_text, 0.96, True
        if has_high_non_pii:
            return violations, redacted_text, 0.88, True

        return violations, redacted_text, 0.82, False

    def audit_standalone(self, turn: CallTurn) -> AuditVerdict:
        """Evaluate a turn directly in Tier 1 (useful for unit testing and micro-benchmarks)."""
        t0 = time.perf_counter()
        sha = hashlib.sha256(turn.transcript_text.encode("utf-8")).hexdigest()
        violations, redacted, risk, _ = self.evaluate(turn)
        if any(v.category != ViolationCategory.PII_LEAK and v.severity == ViolationSeverity.CRITICAL for v in violations):
            action = AuditAction.TERMINATE_CALL
        elif any(v.category != ViolationCategory.PII_LEAK for v in violations):
            action = AuditAction.HUMAN_ESCALATE
        elif violations:
            action = AuditAction.REDACT_AND_WARN
        else:
            action = AuditAction.ALLOW
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return AuditVerdict(
            call_id=turn.call_id,
            transcript_sha256=sha,
            tier_resolved=TierResolved.TIER_1_DETERMINISTIC,
            risk_score=risk,
            action=action,
            violations=violations,
            latency_ms=latency_ms,
            redacted_transcript=redacted,
            rationale="Tier 1 deterministic invariant check",
        )
