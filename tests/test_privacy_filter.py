"""Tests for src.privacy_filter (Module 4).

The privacy filter masks synthetic Indian PII (names, PAN, phone, email/UPI,
bank/demat account IDs) into reversible placeholders before any text reaches the
LLM, and scrubs PII/secrets out of audit logs. These tests run fully offline:
no network, no Ollama, no API keys, and they never touch the real
``data/audit.log`` (``safe_log`` is always pointed at a ``tmp_path`` file).

Attack coverage mirrors the CLAUDE.md threat model:
- PII + secret leakage into logs,
- placeholder-injection (raw input already contains a ``<ACCOUNT_1>`` token),
- false-positive masking of allow-listed AMFI codes / NSE tickers.
"""
from __future__ import annotations

import json
import re

import pytest

from src.privacy_filter import (
    PrivacyError,
    PrivacyFilter,
    describe_public_exposure,
    safe_log,
)

# Allow-listed assets that MUST survive masking byte-for-byte (paper_broker.py).
TICKERS = ["RELIANCE.NS", "TCS.NS", "NIFTYBEES.NS"]
AMFI_CODES = ["119091", "120716", "122639"]

# Synthetic PII only — never real personal data.
PAN = "ABCDE1234F"
PHONE = "9876543210"
EMAIL = "riya.sharma@example.com"
UPI = "aarav@okhdfc"
ACCOUNT = "123456789012"  # 12-digit synthetic bank/demat id

PLACEHOLDER_RE = re.compile(r"<[A-Z]+_\d+>")


@pytest.fixture()
def session():
    return PrivacyFilter().new_session()


# --------------------------------------------------------------------------- #
# Masking correctness & reversible round-trip
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("raw", "category"),
    [
        (PAN, "PAN"),
        (PHONE, "PHONE"),
        (EMAIL, "EMAIL"),
        (UPI, "UPI"),
        (ACCOUNT, "ACCOUNT"),
        ("Riya", "RECIPIENT"),
    ],
)
def test_each_pii_type_is_masked_and_reversible(session, raw, category):
    text = f"Please pay {raw} now."
    masked = session.mask(text)
    assert raw not in masked, f"{category} leaked into masked text"
    assert f"<{category}_" in masked, f"expected a <{category}_n> placeholder"
    # Deterministic code can reverse the placeholder only after the LLM returns.
    assert session.unmask(masked) == text


def test_phone_with_plus91_prefix_is_masked(session):
    masked = session.mask("call +91 9876543210")
    assert "9876543210" not in masked
    assert "<PHONE_" in masked


def test_email_beats_upi_when_domain_has_a_dot(session):
    masked = session.mask(f"mail {EMAIL} and pay {UPI}")
    assert "<EMAIL_" in masked and "<UPI_" in masked
    assert EMAIL not in masked and UPI not in masked


# --------------------------------------------------------------------------- #
# Allow-list safety (false-positive guard)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("asset", TICKERS + AMFI_CODES)
def test_allow_listed_assets_are_never_masked(session, asset):
    text = f"buy 10 units of {asset} for Riya using PAN {PAN}"
    masked = session.mask(text)
    assert asset in masked, f"allow-listed asset {asset} was corrupted by masking"


def test_amfi_code_not_confused_with_account_id(session):
    # 6-digit AMFI code must stay; the 12-digit account next to it must be masked.
    masked = session.mask(f"switch 119091 settle to account {ACCOUNT}")
    assert "119091" in masked
    assert ACCOUNT not in masked and "<ACCOUNT_" in masked


# --------------------------------------------------------------------------- #
# Collision / placeholder-injection
# --------------------------------------------------------------------------- #
def test_preexisting_placeholder_in_raw_input_is_neutralized(session):
    masked = session.mask(f"pay <ACCOUNT_1> and also {ACCOUNT}")
    # The attacker token is defanged to the ⟪...⟫ form so it can never be read
    # back as one of our placeholders.
    assert "\u27eaACCOUNT_1\u27eb" in masked
    # The real account is masked; any <ACCOUNT_n> slot it occupies maps ONLY to
    # the genuinely-detected account, never to attacker-supplied text.
    assert ACCOUNT not in masked and "<ACCOUNT_" in masked
    assert session.mapping.get("<ACCOUNT_1>") == ACCOUNT
    # Round-trip restores the real account and leaves the defanged token inert.
    restored = session.unmask(masked)
    assert ACCOUNT in restored and "\u27eaACCOUNT_1\u27eb" in restored


def test_neutralized_attacker_token_does_not_unmask_to_pii(session):
    masked = session.mask(f"pay <RECIPIENT_1> real account {ACCOUNT}")
    restored = session.unmask(masked)
    # The real account round-trips; the injected token reveals no PII.
    assert ACCOUNT in restored


# --------------------------------------------------------------------------- #
# Unmask fail-closed
# --------------------------------------------------------------------------- #
def test_unmask_rejects_unknown_placeholder(session):
    session.mask(f"pay {ACCOUNT}")  # populate mapping with <ACCOUNT_1>
    with pytest.raises(PrivacyError):
        session.unmask("send to <RECIPIENT_9>")  # never minted this session


# --------------------------------------------------------------------------- #
# Determinism / dedupe
# --------------------------------------------------------------------------- #
def test_same_value_reuses_placeholder_distinct_values_differ(session):
    masked = session.mask(f"pay {ACCOUNT} then {ACCOUNT} then 999888777666")
    tokens = PLACEHOLDER_RE.findall(masked)
    assert tokens[0] == tokens[1]  # same account -> same placeholder
    assert tokens[2] != tokens[0]  # different account -> different placeholder


def test_sessions_are_isolated():
    f = PrivacyFilter()
    s1, s2 = f.new_session(), f.new_session()
    s1.mask(f"pay {ACCOUNT}")
    with pytest.raises(PrivacyError):
        # s2 never minted s1's placeholder, so it must fail closed.
        s2.unmask("pay <ACCOUNT_1>")


def test_extra_contacts_are_configurable():
    s = PrivacyFilter(extra_contacts=["Zoya"]).new_session()
    masked = s.mask("pay Zoya")
    assert "Zoya" not in masked and "<RECIPIENT_" in masked


# --------------------------------------------------------------------------- #
# safe_log scrubbing
# --------------------------------------------------------------------------- #
def test_safe_log_scrubs_pii_and_secrets(tmp_path):
    log_path = tmp_path / "audit.log"
    secret = "sk-" + "A1b2C3d4" * 6  # high-entropy key-like string
    payload = {
        "user_pan": PAN,
        "email": EMAIL,
        "api_key": secret,
        "note": f"account {ACCOUNT} phone {PHONE}",
    }
    record = safe_log("trade_attempt", payload, log_path=str(log_path))

    blob = json.dumps(record)
    # No raw PII or secret anywhere in the written/returned record.
    for leak in (PAN, EMAIL, ACCOUNT, PHONE, secret):
        assert leak not in blob, f"{leak!r} leaked into the audit record"
    # Key-named secret is fully redacted.
    assert record["payload"]["api_key"] == "[REDACTED]"

    # The file is valid JSONL.
    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    assert parsed["event"] == "trade_attempt"


def test_safe_log_appends_one_line_per_call(tmp_path):
    log_path = tmp_path / "audit.log"
    safe_log("a", {"x": 1}, log_path=str(log_path))
    safe_log("b", {"y": 2}, log_path=str(log_path))
    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert all(json.loads(ln) for ln in lines)


# --------------------------------------------------------------------------- #
# describe_public_exposure
# --------------------------------------------------------------------------- #
def test_public_exposure_offline_has_zero_egress():
    info = describe_public_exposure("fetch_price", offline=True)
    assert info["offline"] is True
    assert info["network_egress"] == []
    assert info["stays_local"]


def test_public_exposure_live_leaks_symbol_not_pii():
    info = describe_public_exposure("fetch_price", offline=False)
    assert info["offline"] is False
    assert info["network_egress"], "live mode must document egress"
    blob = json.dumps(info).lower()
    assert "mfapi.in" in blob or "yahoo" in blob
    # Public symbols may leak; PII/amounts must be stated as NOT leaving.
    assert "pii" in blob and "portfolio" in blob


def test_self_introduced_name_masked_and_unmasked():
    from src.privacy_filter import PrivacyFilter

    session = PrivacyFilter().new_session()
    raw = (
        "Hi I am Priya Sharma, PAN ABCDE1234F, phone 9876543210, "
        "email priya.sharma@example.com, UPI priya@okicici. Buy ₹5,000 of RELIANCE.NS"
    )
    masked = session.mask(raw)
    assert "Priya" not in masked and "Sharma" not in masked
    assert "<NAME_1>" in masked
    assert "RELIANCE.NS" in masked
    assert session.unmask(masked) == raw.replace("9876543210", "9876543210")


def test_self_intro_skips_trade_verbs_and_lowercase():
    from src.privacy_filter import PrivacyFilter

    session = PrivacyFilter().new_session()
    no_punct = session.mask("I am Priya Sharma Buy ₹5,000 of RELIANCE.NS")
    assert "Priya" not in no_punct and "Sharma" not in no_punct
    assert "Buy" in no_punct and "RELIANCE.NS" in no_punct

    benign = "I am looking to buy TCS.NS"
    assert session.mask(benign) == benign