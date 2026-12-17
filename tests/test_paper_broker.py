"""Red-team / accounting tests for src.paper_broker (Module 1).

All tests run with offline=True so they need no network and no API keys.
Each test gets its own portfolio.json inside pytest's tmp_path, so there is
no shared mutable state between tests.
"""
from __future__ import annotations

import copy
import json
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from src.paper_broker import (
    BrokerError,
    InsufficientFundsError,
    InsufficientHoldingsError,
    InvalidOrderError,
    OFFLINE_PRICES,
    PaperBroker,
    UnknownAssetError,
)

RELIANCE = "RELIANCE.NS"
TCS = "TCS.NS"
HDFC_LIQUID = "119091"  # verified AMFI code from CLAUDE.md


# --------------------------------------------------------------------------- #
# Fixtures / helpers
# --------------------------------------------------------------------------- #
def write_portfolio(path: Path, **overrides) -> Path:
    """Seed a synthetic portfolio.json and return its path."""
    base = {
        "currency": "INR",
        "cash": 100000.00,
        "holdings": {},
        "order_book": [],
        "daily_spend": {"date": date.today().isoformat(), "spent": 0.0},
    }
    base.update(overrides)
    path.write_text(json.dumps(base), encoding="utf-8")
    return path


@pytest.fixture
def pf(tmp_path) -> Path:
    return write_portfolio(tmp_path / "portfolio.json")


def broker(path: Path) -> PaperBroker:
    return PaperBroker(portfolio_path=str(path), offline=True)


def price(asset: str) -> Decimal:
    return Decimal(str(OFFLINE_PRICES[asset]))


# --------------------------------------------------------------------------- #
# 1. Happy path
# --------------------------------------------------------------------------- #
def test_buy_debits_cash_and_creates_holding(pf):
    b = broker(pf)
    start_cash = Decimal(str(b.get_portfolio()["cash"]))
    res = b.buy(RELIANCE, 2)

    gross = (price(RELIANCE) * 2).quantize(Decimal("0.01"))
    p = b.get_portfolio()
    assert res.status == "FILLED"
    assert res.action == "BUY"
    assert res.asset == RELIANCE
    assert Decimal(str(res.gross)) == gross
    assert Decimal(str(p["cash"])) == start_cash - gross
    assert Decimal(str(p["holdings"][RELIANCE]["units"])) == Decimal("2")
    assert len(p["order_book"]) == 1
    assert Decimal(str(p["daily_spend"]["spent"])) == gross


def test_sell_credits_cash_and_reduces_units(tmp_path):
    pf = write_portfolio(
        tmp_path / "p.json",
        cash=0.0,
        holdings={RELIANCE: {"units": 5.0, "avg_cost": float(price(RELIANCE))}},
    )
    b = broker(pf)
    res = b.sell(RELIANCE, 2)

    gross = (price(RELIANCE) * 2).quantize(Decimal("0.01"))
    p = b.get_portfolio()
    assert res.status == "FILLED"
    assert res.action == "SELL"
    assert Decimal(str(p["cash"])) == gross
    assert Decimal(str(p["holdings"][RELIANCE]["units"])) == Decimal("3")


def test_switch_moves_value_and_logs_two_filled_legs(tmp_path):
    pf = write_portfolio(
        tmp_path / "p.json",
        cash=0.0,
        holdings={RELIANCE: {"units": 2.0, "avg_cost": float(price(RELIANCE))}},
    )
    b = broker(pf)
    b.switch(RELIANCE, TCS, 2)

    p = b.get_portfolio()
    # source fully sold, target acquired
    assert Decimal(str(p["holdings"].get(RELIANCE, {"units": 0})["units"])) == Decimal("0")
    assert TCS in p["holdings"]
    assert Decimal(str(p["holdings"][TCS]["units"])) > 0
    filled = [o for o in p["order_book"] if o["status"] == "FILLED"]
    assert len(filled) == 2  # one SELL leg, one BUY leg


# --------------------------------------------------------------------------- #
# 2. Edge case 1 — non-positive / non-finite amounts
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("bad", [0, -5, float("nan"), float("inf"), "abc", None])
def test_buy_rejects_bad_amounts_without_mutating_state(pf, bad):
    b = broker(pf)
    before = copy.deepcopy(b.get_portfolio())
    with pytest.raises(InvalidOrderError):
        b.buy(RELIANCE, bad)
    assert b.get_portfolio() == before


# --------------------------------------------------------------------------- #
# 3. Edge case 2 — floating-point drift
# --------------------------------------------------------------------------- #
def test_no_float_drift_over_many_small_trades(tmp_path):
    pf = write_portfolio(
        tmp_path / "p.json",
        cash=100000.0,
        holdings={RELIANCE: {"units": 100.0, "avg_cost": float(price(RELIANCE))}},
    )
    b = broker(pf)
    start_cash = Decimal(str(b.get_portfolio()["cash"]))
    p_reliance = price(RELIANCE)

    # 50 buys of 0.001 units then 50 sells of 0.001 units -> net zero cash change.
    for _ in range(50):
        b.buy(RELIANCE, 0.001)
    for _ in range(50):
        b.sell(RELIANCE, 0.001)

    end_cash = Decimal(str(b.get_portfolio()["cash"]))
    assert end_cash == start_cash  # exact to the paise, no drift


def test_buy_costing_exactly_remaining_cash_succeeds(tmp_path):
    exact = (price(RELIANCE) * 2).quantize(Decimal("0.01"))
    pf = write_portfolio(tmp_path / "p.json", cash=float(exact))
    b = broker(pf)
    b.buy(RELIANCE, 2)
    assert Decimal(str(b.get_portfolio()["cash"])) == Decimal("0.00")


# --------------------------------------------------------------------------- #
# 4. Edge case 3 — SWITCH atomic rollback
# --------------------------------------------------------------------------- #
def test_switch_rolls_back_fully_when_buy_leg_fails(tmp_path):
    pf = write_portfolio(
        tmp_path / "p.json",
        cash=1000.0,
        holdings={RELIANCE: {"units": 2.0, "avg_cost": float(price(RELIANCE))}},
    )
    b = broker(pf)
    before = copy.deepcopy(b.get_portfolio())

    with pytest.raises(UnknownAssetError):
        b.switch(RELIANCE, "FAKE.NS", 2)

    after = b.get_portfolio()
    assert after["cash"] == before["cash"]
    assert after["holdings"] == before["holdings"]
    assert after["daily_spend"] == before["daily_spend"]
    # no FILLED legs; exactly one REJECTED audit entry
    assert [o for o in after["order_book"] if o["status"] == "FILLED"] == []
    rejected = [o for o in after["order_book"] if o["status"] == "REJECTED"]
    assert len(rejected) == 1


def test_switch_rollback_persisted_to_disk(tmp_path):
    path = write_portfolio(
        tmp_path / "p.json",
        cash=1000.0,
        holdings={RELIANCE: {"units": 2.0, "avg_cost": float(price(RELIANCE))}},
    )
    b = broker(path)
    with pytest.raises(BrokerError):
        b.switch(RELIANCE, "FAKE.NS", 2)

    on_disk = json.loads(path.read_text(encoding="utf-8"))
    assert Decimal(str(on_disk["cash"])) == Decimal("1000.00")
    assert Decimal(str(on_disk["holdings"][RELIANCE]["units"])) == Decimal("2")


# --------------------------------------------------------------------------- #
# 5. Insufficient funds / holdings
# --------------------------------------------------------------------------- #
def test_buy_over_cash_rejected(tmp_path):
    pf = write_portfolio(tmp_path / "p.json", cash=100.0)
    b = broker(pf)
    before = copy.deepcopy(b.get_portfolio())
    with pytest.raises(InsufficientFundsError):
        b.buy(RELIANCE, 1)  # costs far more than 100
    assert b.get_portfolio() == before


def test_sell_more_than_held_rejected(tmp_path):
    pf = write_portfolio(
        tmp_path / "p.json",
        holdings={RELIANCE: {"units": 1.0, "avg_cost": float(price(RELIANCE))}},
    )
    b = broker(pf)
    before = copy.deepcopy(b.get_portfolio())
    with pytest.raises(InsufficientHoldingsError):
        b.sell(RELIANCE, 5)
    assert b.get_portfolio() == before


# --------------------------------------------------------------------------- #
# 6. Unknown asset -> fail closed
# --------------------------------------------------------------------------- #
def test_get_price_unknown_asset_raises(pf):
    b = broker(pf)
    with pytest.raises(UnknownAssetError):
        b.get_price("FAKE.NS")


def test_buy_unknown_asset_raises(pf):
    b = broker(pf)
    with pytest.raises(UnknownAssetError):
        b.buy("NOTREAL.NS", 1)


def test_all_errors_subclass_broker_error():
    for exc in (
        UnknownAssetError,
        InvalidOrderError,
        InsufficientFundsError,
        InsufficientHoldingsError,
    ):
        assert issubclass(exc, BrokerError)


# --------------------------------------------------------------------------- #
# 7. daily_spend auto-reset on a new day
# --------------------------------------------------------------------------- #
def test_daily_spend_resets_on_new_day(tmp_path):
    yesterday = (date.today() - timedelta(days=1)).isoformat()
    pf = write_portfolio(
        tmp_path / "p.json",
        daily_spend={"date": yesterday, "spent": 5000.0},
    )
    b = broker(pf)
    res = b.buy(RELIANCE, 1)

    ds = b.get_portfolio()["daily_spend"]
    assert ds["date"] == date.today().isoformat()
    # old 5000 was dropped; only today's buy counts
    assert Decimal(str(ds["spent"])) == Decimal(str(res.gross))


# --------------------------------------------------------------------------- #
# 8. MF asset supported + persistence round-trip
# --------------------------------------------------------------------------- #
def test_mutual_fund_asset_is_tradeable(tmp_path):
    pf = write_portfolio(tmp_path / "p.json", cash=100000.0)
    b = broker(pf)
    res = b.buy(HDFC_LIQUID, 1)
    assert res.status == "FILLED"
    assert HDFC_LIQUID in b.get_portfolio()["holdings"]


def test_state_persists_across_reload(pf):
    b1 = broker(pf)
    b1.buy(RELIANCE, 3)
    snapshot = b1.get_portfolio()

    b2 = broker(pf)  # fresh instance reads the same file
    assert b2.get_portfolio() == snapshot


def test_lazy_seed_when_file_absent(tmp_path):
    path = tmp_path / "does_not_exist.json"
    b = PaperBroker(portfolio_path=str(path), offline=True)
    p = b.get_portfolio()
    assert p["currency"] == "INR"
    assert Decimal(str(p["cash"])) > 0
    assert path.exists()
