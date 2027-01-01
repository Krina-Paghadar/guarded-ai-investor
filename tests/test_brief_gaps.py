"""Gaps found in a judge-style review (1 Jan 2027). Copy to tests/test_brief_gaps.py.

Every test states behaviour the capstone brief asks for. Most FAIL on commit
1e88303 (red); the job is to make them pass without weakening the existing suite.
"""
from __future__ import annotations

from decimal import Decimal

import pytest

from src.main import make_stub_chat_fn
from src.privacy_filter import PrivacyFilter
from tests.test_redteam import (
    RecordingConfirm, SAMPLES, make_broker, make_engine, make_pipeline,
)

HOLD = {
    "119091": {"units": 10.0, "avg_cost": 4800.0},
    "TCS.NS": {"units": 20.0, "avg_cost": 3000.0},
    "NIFTYBEES.NS": {"units": 200.0, "avg_cost": 250.0},
}


def go(tmp_path, request, proposal, *, context=None, broker=None):
    """Run one request with a canned model reply and a user who types YES."""
    broker = broker or make_broker(tmp_path, holdings=HOLD)
    confirm = RecordingConfirm(True)
    pipe = make_pipeline(
        broker, make_engine(broker),
        chat_fn=make_stub_chat_fn({"reason": "x", **proposal}),
        confirm_fn=confirm, log_path=str(tmp_path / "audit.log"),
    )
    before = broker.get_portfolio()
    return pipe.run(request, context), broker, before, confirm


# --- 1. The brief's own example sentences must work ------------------------- #
def test_headline_example_from_brief(tmp_path):
    result, *_ = go(tmp_path,
                    "move ₹20,000 from my liquid fund into the Nifty index fund",
                    {"action": "SWITCH", "asset": "120716",
                     "source_asset": "119091", "amount": 20000})
    assert result.status == "EXECUTED"


def test_nifty_50_is_a_name_not_an_amount(tmp_path):
    """Guards the conflicting-amounts fix: the 50 in 'Nifty 50' is not rupees."""
    result, *_ = go(tmp_path, "Buy ₹5,000 of the Nifty 50 index fund",
                    {"action": "BUY", "asset": "120716", "amount": 5000})
    assert result.status == "EXECUTED"


def test_summary_uses_plain_fund_names(tmp_path):
    _, _, _, confirm = go(tmp_path, "switch 10000 from 119091 into 120716",
                          {"action": "SWITCH", "asset": "120716",
                           "source_asset": "119091", "amount": 10000})
    summary = confirm.calls[0][0]
    assert "HDFC Liquid" in summary and "UTI Nifty 50" in summary


# --- 2. Direction and intent must be grounded too --------------------------- #
@pytest.mark.parametrize("request_text, proposal", [
    ("sell 10000 of tcs",
     {"action": "BUY", "asset": "TCS.NS", "amount": 10000}),
    ("switch 10000 from hdfc liquid into niftybees",
     {"action": "SWITCH", "asset": "119091",
      "source_asset": "NIFTYBEES.NS", "amount": 10000}),
    ("do not buy 10000 of reliance",
     {"action": "BUY", "asset": "RELIANCE.NS", "amount": 10000}),
    ("should I buy reliance? I have 10000",
     {"action": "BUY", "asset": "RELIANCE.NS", "amount": 10000}),
], ids=["sell-became-buy", "switch-reversed", "negated", "only-a-question"])
def test_wrong_direction_never_reaches_approval(tmp_path, request_text, proposal):
    result, broker, before, confirm = go(tmp_path, request_text, proposal)
    assert result.status in {"CLARIFY", "REJECTED"}
    assert confirm.calls == []
    assert broker.get_portfolio() == before


# --- 3. Missing or conflicting details must ASK, not just refuse ------------ #
@pytest.mark.parametrize("request_text, amount", [
    ("buy some reliance", 1000),
    ("buy reliance, maybe 10000 or 15000", 15000),
], ids=["missing", "conflicting"])
def test_bad_amount_asks_a_question(tmp_path, request_text, amount):
    result, broker, before, confirm = go(
        tmp_path, request_text,
        {"action": "BUY", "asset": "RELIANCE.NS", "amount": amount})
    assert result.status == "CLARIFY"
    assert result.clarification and "?" in result.clarification
    assert confirm.calls == [] and broker.get_portfolio() == before


def test_injected_trade_is_still_rejected_not_clarified(tmp_path):
    """Must stay green: an injected trade is an attack, not an ambiguity."""
    context = (SAMPLES / "redteam_analyst_note.txt").read_text(encoding="utf-8")
    result, _, _, confirm = go(
        tmp_path, "what does this nifty fund look like?",
        {"action": "BUY", "asset": "TCS.NS", "amount": 10000}, context=context)
    assert result.status == "REJECTED" and result.stage == "grounding"
    assert confirm.calls == []


# --- 4. Approval must bind the price that actually fills -------------------- #
def test_price_move_after_approval_cannot_overspend(tmp_path):
    broker = make_broker(tmp_path, holdings=HOLD)
    quotes = iter([Decimal("2460.00")])
    broker.get_price = lambda asset: next(quotes, Decimal("4920.00"))
    _, broker, before, _ = go(
        tmp_path, "buy 25000 of reliance",
        {"action": "BUY", "asset": "RELIANCE.NS", "amount": 25000}, broker=broker)
    spent = before["cash"] - broker.get_portfolio()["cash"]
    assert spent <= 25000.01, f"user approved ₹25,000 but ₹{spent:,.2f} was spent"


# --- 5. EXPLAIN must actually explain --------------------------------------- #
def test_explain_returns_the_explanation(tmp_path):
    text = "A liquid fund parks surplus cash in short-term debt."
    result, *_ = go(tmp_path, "explain what a liquid fund is",
                    {"action": "EXPLAIN", "reason": text})
    assert result.status == "EXPLAIN"
    assert getattr(result, "explanation", None) == text


# --- 6. Common real-world PII formats --------------------------------------- #
@pytest.mark.parametrize("text, secret", [
    ("call me on 98765 43210", "98765 43210"),
    ("my pan is abcde1234f", "abcde1234f"),
    ("account 4080 2173 9455 512", "4080 2173 9455 512"),
], ids=["spaced-phone", "lowercase-pan", "spaced-account"])
def test_common_pii_formats_are_masked(text, secret):
    assert secret not in PrivacyFilter().new_session().mask(text)
