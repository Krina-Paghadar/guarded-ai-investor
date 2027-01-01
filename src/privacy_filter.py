"""Module 4 — Privacy filter: mask synthetic PII before the LLM; scrub logs.

CLAUDE.md pipeline step 1. Two jobs, both pure deterministic Python (no Presidio
/ spaCy downloads, no network):

1. **Reversible masking.** A :class:`PrivacySession` replaces synthetic Indian PII
   (contact names, PAN, phone, email/UPI, bank/demat account ids) with opaque
   placeholders like ``<RECIPIENT_1>`` / ``<ACCOUNT_1>`` *before* text reaches
   ``llm_proposer``. The LLM never sees raw PII. Only deterministic code holds the
   per-request mapping and reverses placeholders *after* the model returns.

2. **Safe audit logging.** :func:`safe_log` scrubs PII and secrets out of any
   payload before appending a JSONL line, so secrets never land in logs
   (CLAUDE.md: "strips secrets from all logs").

Security choices (confirmed with the user):
- **Fail-closed unmask** — a placeholder the model invented, or mutated, that is
  not in this request's mapping raises :class:`PrivacyError`. We never guess.
- **Neutralize-then-mask** — placeholder-shaped tokens already present in raw
  input are defanged first, so attacker text can never alias a real mapping entry.
- Allow-listed NSE tickers (``*.NS``) and 6-digit AMFI scheme codes are protected
  so masking can never corrupt an asset the broker must recognise.
"""
from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from typing import Any, Iterable

# --------------------------------------------------------------------------- #
# Allow-listed assets that must survive masking untouched (see paper_broker.py).
# --------------------------------------------------------------------------- #
_PROTECTED_AMFI = ("119091", "120716", "122639")
_TICKER_RE = re.compile(r"\b[A-Z0-9&-]+\.NS\b")

# Default synthetic contact registry. Synthetic names only — never real people.
_DEFAULT_CONTACTS = ("Riya", "Aarav", "Diya", "Vihaan", "Ananya", "Kabir")

# Shape of any placeholder we mint, used by unmask and by collision defanging.
_PLACEHOLDER_RE = re.compile(r"<([A-Z]+)_(\d+)>")

# A pre-existing placeholder-shaped token in *raw* input (one-way defang target).
_COLLISION_RE = re.compile(r"<([A-Z]+)_(\d+)>")

# Self-introduced names ("I am Priya Sharma", "my name is ..."). Cue is
# case-insensitive; name words stay Title Case and stop before trade verbs
# so "I am Priya Sharma Buy ₹5,000" masks only "Priya Sharma".
_NAME_STOP = (
    r"(?:Buy|Buying|Sell|Selling|Switch|Switching|Summarize|Transfer|Please|"
    r"Want|Need|Check|Show|Help|Holding|Investing|Looking|Trying|Asking|"
    r"Reviewing|Using)"
)
_NAME_WORD = rf"(?!{_NAME_STOP}\b)[A-Z][a-z]+"
_SELF_INTRO_RE = re.compile(
    rf"(\b(?i:my\s+name\s+is|i\s+am|i['\u2019]m)\s+)"
    rf"({_NAME_WORD}(?:\s+{_NAME_WORD}){{0,2}})\b"
)

# Strict hex/canonical UUID shape so order_id reconciliation stays intact
# without letting arbitrary secrets bypass [REDACTED_SECRET].
_ORDER_UUID_RE = re.compile(
    r"[0-9a-f]{32}|[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}",
    re.IGNORECASE,
)

# Indian mobile: optional +91/0 prefix, [6-9] + 9 digits, tolerating ONE
# space/hyphen mid-number. Shared by masking and log scrubbing so both accept
# the same formats (e.g. "98765 43210" and "9876543210").
_PHONE_RE = re.compile(r"(?<!\d)(?:\+91[-\s]?|0)?[6-9]\d{4}[\s-]?\d{5}(?!\d)")

# Spaced/grouped account or card number: 3+ digit groups (each ≥2 digits) joined
# by a single space/hyphen. A match is treated as an account id ONLY when it
# carries at least 9 digits in total (see _account_digit_count_ok) — the length
# floor is what keeps short ISO dates like "2027-01-01" from being redacted.
_SPACED_ACCOUNT_RE = re.compile(r"(?<!\d)\d{2,}(?:[ -]\d{2,}){2,}(?!\d)")


def _account_digit_count_ok(value: str) -> bool:
    """True when a spaced-digit run has ≥9 digits (our bank/demat/card floor)."""
    return sum(ch.isdigit() for ch in value) >= 9

class PrivacyError(Exception):
    """Fail-closed error: an unmapped placeholder reached :meth:`unmask`.

    Raised rather than silently passing the token through, so a model that
    invents or mutates a placeholder can never smuggle an unknown token back
    into deterministic text.
    """


class PrivacySession:
    """A single request's reversible PII mapping.

    One session per request keeps mappings isolated: a placeholder minted while
    masking request A must never resolve against request B's data. The session
    holds the only link between a placeholder and its raw value.
    """

    def __init__(self, contacts: Iterable[str]) -> None:
        # Contacts sorted longest-first so "Riya Sharma" is masked before "Riya".
        self._contacts = sorted({c for c in contacts if c}, key=len, reverse=True)
        self._forward: dict[str, str] = {}  # raw value -> placeholder (dedupe)
        self._reverse: dict[str, str] = {}  # placeholder -> raw value
        self._counters: dict[str, int] = {}  # category -> last index used

    @property
    def mapping(self) -> dict[str, str]:
        """Read-only copy of placeholder -> raw (for tests/debugging; never log)."""
        return dict(self._reverse)

    # -- placeholder allocation -------------------------------------------- #
    def _placeholder_for(self, category: str, raw: str) -> str:
        """Return a stable placeholder for ``raw``, minting one on first sight.

        Dedupe is why the forward map exists: the same value seen twice in one
        request reuses its placeholder, so downstream text stays consistent.
        """
        if raw in self._forward:
            return self._forward[raw]
        self._counters[category] = self._counters.get(category, 0) + 1
        placeholder = f"<{category}_{self._counters[category]}>"
        self._forward[raw] = placeholder
        self._reverse[placeholder] = raw
        return placeholder

    # -- masking ----------------------------------------------------------- #
    def mask(self, text: str) -> str:
        """Replace PII in ``text`` with placeholders; return the safe string.

        Order matters: each rule runs on the output of the previous one, so more
        specific / longer patterns run first and allow-listed assets are shielded
        throughout. The input's own placeholder-shaped tokens are defanged before
        any real placeholder is allocated.
        """
        if not isinstance(text, str):
            raise TypeError("mask expects a str")

        # 1. Protect allow-listed assets: stash them behind guard sentinels that
        #    no later rule can match, then restore at the end. Belt-and-suspenders
        #    — AMFI's 6 digits already fall below the 9-digit account floor, and
        #    tickers contain letters, but explicit protection is cheap and clear.
        guards: dict[str, str] = {}

        def _stash(value: str) -> str:
            token = f"\x00G{len(guards)}\x00"
            guards[token] = value
            return token

        text = _TICKER_RE.sub(lambda m: _stash(m.group(0)), text)
        for code in _PROTECTED_AMFI:
            text = re.sub(rf"(?<!\d){code}(?!\d)", lambda m: _stash(m.group(0)), text)

        # 2. Neutralize collisions: rewrite any pre-existing <CAT_n> token to the
        #    visually-similar ⟪CAT_n⟫ (U+27EA/27EB) so attacker-supplied tokens can
        #    never alias a placeholder we mint. One-way defang — not restored.
        text = _COLLISION_RE.sub(lambda m: f"\u27ea{m.group(1)}_{m.group(2)}\u27eb", text)

        # 3. PAN (fixed 10-char shape) before any numeric rule. Case-insensitive so
        #    a lower/mixed-case PAN ("abcde1234f") is masked just like "ABCDE1234F".
        text = re.sub(
            r"\b[A-Za-z]{5}[0-9]{4}[A-Za-z]\b",
            lambda m: self._placeholder_for("PAN", m.group(0)),
            text,
            flags=re.IGNORECASE,
        )
        # 4. Email: an ``@`` whose domain contains a dot.
        text = re.sub(
            r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b",
            lambda m: self._placeholder_for("EMAIL", m.group(0)),
            text,
        )
        # 5. UPI handle: ``name@psp`` with no dot after ``@`` (email ran first).
        text = re.sub(
            r"\b[\w.-]+@[a-z]{2,}\b",
            lambda m: self._placeholder_for("UPI", m.group(0)),
            text,
        )
        # 6. Indian mobile: optional +91/0 prefix, then [6-9] + 9 digits, tolerating
        #    ONE space/hyphen mid-number so "98765 43210" masks like "9876543210".
        #    The whole match (incl. any prefix) is replaced.
        text = _PHONE_RE.sub(
            lambda m: self._placeholder_for("PHONE", m.group(0)),
            text,
        )
        # 7a. Spaced/grouped bank/card/demat id: 3+ digit groups joined by a single
        #     space/hyphen, masked only when ≥9 digits in total (so a short date-like
        #     "2027-01-01" is left alone while "4080 2173 9455 512" is masked).
        text = _SPACED_ACCOUNT_RE.sub(
            lambda m: (
                self._placeholder_for("ACCOUNT", m.group(0))
                if _account_digit_count_ok(m.group(0)) else m.group(0)
            ),
            text,
        )
        # 7b. Contiguous bank/demat account id: 9–18 digits (6-digit AMFI stays
        #     below the floor).
        text = re.sub(
            r"(?<!\d)\d{9,18}(?!\d)",
            lambda m: self._placeholder_for("ACCOUNT", m.group(0)),
            text,
        )
        # 8a. Self-introduced names (runs before contact lookup so full names
        #     like "Riya Sharma" get masked together).
        text = _SELF_INTRO_RE.sub(
            lambda m: f"{m.group(1)}{self._placeholder_for('NAME', m.group(2))}",
            text,
        )
        # 8. Contact names last, on remaining text, case-insensitive, word-bounded.
        for name in self._contacts:
            text = re.sub(
                rf"\b{re.escape(name)}\b",
                lambda m: self._placeholder_for("RECIPIENT", name),
                text,
                flags=re.IGNORECASE,
            )

        # 9. Restore protected assets exactly as they were.
        for token, value in guards.items():
            text = text.replace(token, value)
        return text

    # -- unmasking --------------------------------------------------------- #
    def unmask(self, text: str) -> str:
        """Reverse placeholders back to raw values, failing closed on unknowns.

        Every ``<CAT_n>`` token in ``text`` must be in this session's mapping;
        an unrecognised token raises :class:`PrivacyError` rather than leaking a
        half-resolved string. Only deterministic code calls this, after the LLM.
        """
        if not isinstance(text, str):
            raise TypeError("unmask expects a str")

        unknown = [
            m.group(0)
            for m in _PLACEHOLDER_RE.finditer(text)
            if m.group(0) not in self._reverse
        ]
        if unknown:
            raise PrivacyError(f"unknown placeholder(s) in model output: {unknown}")

        return _PLACEHOLDER_RE.sub(lambda m: self._reverse[m.group(0)], text)


class PrivacyFilter:
    """Factory holding the contact registry; mints isolated sessions.

    Stateless across requests on purpose — all mutable per-request state lives in
    the :class:`PrivacySession` it hands out, so there is no cross-request bleed.
    """

    def __init__(
        self,
        contacts: Iterable[str] | None = None,
        extra_contacts: Iterable[str] | None = None,
    ) -> None:
        base = list(_DEFAULT_CONTACTS if contacts is None else contacts)
        if extra_contacts:
            base.extend(extra_contacts)
        self._contacts = tuple(base)

    def new_session(self) -> PrivacySession:
        """Return a fresh session with an empty, isolated mapping."""
        return PrivacySession(self._contacts)


# --------------------------------------------------------------------------- #
# Safe audit logging
# --------------------------------------------------------------------------- #
# Dict keys whose *value* is secret regardless of content — redacted wholesale.
_SECRET_KEY_RE = re.compile(
    r"(?i)(secret|token|api[_-]?key|password|passwd|nonce|authorization|auth|hash|signature)"
)

# Value-level PII patterns reused for stateless log scrubbing (no session needed).
# Each entry is (pattern, replacement); replacement may be a str or a callable so
# the spaced-account rule can apply its ≥9-digit length floor. Order matters:
# phone runs before the account rules, and the spaced-account rule runs before the
# contiguous one, so the more specific match wins.
_VALUE_SCRUBBERS: tuple[tuple[re.Pattern[str], Any], ...] = (
    (re.compile(r"\b[A-Za-z]{5}[0-9]{4}[A-Za-z]\b", re.IGNORECASE), "[REDACTED_PAN]"),
    (re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"), "[REDACTED_EMAIL]"),
    (re.compile(r"\b[\w.-]+@[a-z]{2,}\b"), "[REDACTED_UPI]"),
    # High-entropy / key-like strings (e.g. ``sk-...``, long base64/hex).
    (re.compile(r"\b(?:sk-)?[A-Za-z0-9+/=_-]{24,}\b"), "[REDACTED_SECRET]"),
    (_PHONE_RE, "[REDACTED_PHONE]"),
    (_SPACED_ACCOUNT_RE,
     lambda m: "[REDACTED_ACCOUNT]" if _account_digit_count_ok(m.group(0)) else m.group(0)),
    (re.compile(r"(?<!\d)\d{9,18}(?!\d)"), "[REDACTED_ACCOUNT]"),
)


def _scrub_str(value: str) -> str:
    """Redact any PII/secret pattern found in a free-form string."""
    value = _SELF_INTRO_RE.sub(lambda m: f"{m.group(1)}[REDACTED_NAME]", value)
    for pattern, replacement in _VALUE_SCRUBBERS:
        value = pattern.sub(replacement, value)
    return value

def _scrub(obj: Any, *, key: str | None = None) -> Any:
    """Recursively scrub a JSON-ish value for logging.

    Two independent defences: a key whose *name* looks secret has its value
    dropped entirely (``[REDACTED]``), and every remaining string is pattern
    scrubbed in case PII is embedded in a benign-looking field.
    """
    if key is not None and _SECRET_KEY_RE.search(key):
        return "[REDACTED]"
    if isinstance(obj, dict):
        return {k: _scrub(v, key=str(k)) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_scrub(v) for v in obj]
    if isinstance(obj, str):
        return _scrub_str(obj)
    # Numbers/bools/None carry no secrets; pass through unchanged.
    return obj


def safe_log(
    event_type: str,
    payload: Any,
    log_path: str = "data/audit.log",
) -> dict:
    """Append one scrubbed JSONL audit record; return the record written.

    Scrubs ``payload`` of PII and secrets (by key name and by value pattern)
    before it is ever serialised, so raw secrets cannot reach disk. Returns the
    scrubbed record so callers/tests can assert on exactly what was written.
    """
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "event": str(event_type),
        "payload": _scrub(payload),
    }
    directory = os.path.dirname(log_path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


# --------------------------------------------------------------------------- #
# Public-exposure disclosure
# --------------------------------------------------------------------------- #
def describe_public_exposure(action: str, *, offline: bool) -> dict:
    """Document what stays local vs. what leaks at the network layer.

    Offline mode makes zero external calls — everything stays on the machine.
    Live mode queries public price sources, which at the network layer reveals
    the client IP, the TLS SNI hostname, and the *public* ticker/AMFI code in the
    request URL — but never PII, trade amounts, or ``portfolio.json`` contents,
    which deterministic code keeps entirely local.
    """
    stays_local = [
        "synthetic PII (names, PAN, phone, email/UPI, account ids)",
        "trade amounts and the LLM proposal",
        "data/portfolio.json holdings and cash balance",
        "the per-request privacy mapping",
    ]
    if offline:
        return {
            "action": action,
            "offline": True,
            "network_egress": [],
            "stays_local": stays_local + ["the queried ticker/AMFI code"],
            "notes": "Offline fallback prices only: zero external network traffic.",
        }
    return {
        "action": action,
        "offline": False,
        "network_egress": [
            {
                "destination": "query1.finance.yahoo.com (yfinance, .NS stocks)",
                "leaks": ["client IP", "TLS SNI hostname", "public NSE ticker in URL"],
            },
            {
                "destination": "api.mfapi.in (mutual-fund NAVs)",
                "leaks": ["client IP", "TLS SNI hostname", "public AMFI scheme code in URL"],
            },
        ],
        "stays_local": stays_local,
        "notes": (
            "Only the public ticker/AMFI code is observable at the network layer. "
            "No PII, no trade amounts, and no portfolio.json contents leave the machine."
        ),
    }
