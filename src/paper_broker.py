"""Module 1 — PaperBroker: deterministic, fail-closed simulated Indian broker.

This is the ONLY component permitted to read/modify ``data/portfolio.json``
(CLAUDE.md invariant). It executes paper trades in INR for NSE equities
(``.NS`` tickers via yfinance) and mutual funds (AMFI scheme codes via
mfapi.in), with hard-coded offline fallback prices so tests run with no
network and no API keys.

Security posture: the broker is pure accounting + execution. It does NOT
enforce the policy limits (the ₹25k per-trade / ₹50k daily caps live in the
policy engine) and never touches the LLM. All money/unit math uses
``decimal.Decimal`` to make balances exact, and every failure path raises a
``BrokerError`` and leaves state untouched (fail-closed).
"""
from __future__ import annotations

import copy
import json
import math
import os
import re
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from decimal import ROUND_DOWN, ROUND_HALF_UP, Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Union

import requests

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
CASH_Q = Decimal("0.01")   # money is tracked to the paise (2 dp)
UNIT_Q = Decimal("0.001")  # units/NAV lots to 3 dp
IST = timezone(timedelta(hours=5, minutes=30))

# A ticker like RELIANCE.NS / TCS.NS / NIFTYBEES.NS.
_STOCK_RE = re.compile(r"^[A-Z0-9&-]+\.NS$")
# An AMFI mutual-fund scheme code is purely numeric.
_MF_RE = re.compile(r"^\d+$")

# Allow-list = the only tradeable assets. A price source is defined for each,
# so membership here is also the "known asset" gate. Values are plausible
# synthetic fallbacks used offline or when a live fetch fails.
OFFLINE_PRICES: dict[str, str] = {
    "RELIANCE.NS": "2460.00",
    "TCS.NS": "3550.00",
    "NIFTYBEES.NS": "280.00",
    "119091": "4900.00",  # HDFC Liquid Fund Direct Growth
    "120716": "160.00",   # UTI Nifty 50 Index Fund Direct Growth
    "122639": "85.00",    # Parag Parikh Flexi Cap Fund Direct Growth
}

_HTTP_TIMEOUT = 2  # seconds; keep live calls from hanging the broker


# --------------------------------------------------------------------------- #
# Exceptions (every broker failure is a BrokerError -> callers fail closed)
# --------------------------------------------------------------------------- #
class BrokerError(Exception):
    """Base class for every broker rejection."""


class UnknownAssetError(BrokerError):
    """Asset is not on the allow-list / has no price source."""


class InvalidOrderError(BrokerError):
    """Order amount is non-positive, non-finite, or the wrong type."""


class InsufficientFundsError(BrokerError):
    """Not enough cash to fund a buy."""


class InsufficientHoldingsError(BrokerError):
    """Not enough units held to fund a sell."""


# --------------------------------------------------------------------------- #
# Result object
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class OrderResult:
    order_id: str
    ts: str
    action: str   # BUY | SELL | SWITCH
    asset: str
    units: float
    price: float
    gross: float
    status: str   # FILLED | REJECTED

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


Number = Union[int, float, Decimal]


# --------------------------------------------------------------------------- #
# Broker
# --------------------------------------------------------------------------- #
class PaperBroker:
    def __init__(self, portfolio_path: str = "data/portfolio.json", *, offline: bool = False) -> None:
        self._path = Path(portfolio_path)
        # Offline when asked explicitly OR when GAI_OFFLINE is set in the env.
        self._offline = bool(offline) or os.environ.get("GAI_OFFLINE") == "1"
        # Source of the most recent get_price() result: "offline" (offline mode),
        # "live" (a successful network fetch), or "fallback" (a live fetch failed
        # and we used the hard-coded offline price). The CLI reads this to warn a
        # user, before they confirm, that a live quote silently fell back.
        self.last_price_source: str | None = None
        # True if ANY get_price() since the last reset_quotes() fell back to an
        # offline price. For a multi-leg SWITCH, last_price_source only reflects the
        # FINAL leg, so this sticky flag lets a caller warn when EITHER leg fell back.
        self.fallback_used: bool = False
        self._state: dict[str, Any] = self._load_or_seed()
        # Normalise a stale daily-spend window as soon as we open the file so
        # reads reflect "today" even before the first trade.
        self._reset_daily_spend_if_stale()

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    @staticmethod
    def _seed() -> dict[str, Any]:
        """A fresh synthetic portfolio (used when no file exists).

        Seeds ₹1,00,000 cash plus 10 units of HDFC Liquid Fund (119091) so the
        brief's headline example — "move ₹20,000 from my liquid fund into the
        Nifty index fund" — has something to sell on the very first run.
        """
        return {
            "currency": "INR",
            "cash": 100000.00,
            "holdings": {"119091": {"units": 10.0, "avg_cost": 4800.0}},
            "order_book": [],
            "daily_spend": {"date": date.today().isoformat(), "spent": 0.0},
        }

    def _load_or_seed(self) -> dict[str, Any]:
        if self._path.exists():
            return json.loads(self._path.read_text(encoding="utf-8"))
        state = self._seed()
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        return state

    def _flush(self) -> None:
        """Write the whole state atomically. Called once per successful op,
        never mid-way through a multi-leg switch, so a crash cannot leave a
        half-applied transaction on disk."""
        tmp = self._path.with_suffix(self._path.suffix + ".tmp")
        tmp.write_text(json.dumps(self._state, indent=2), encoding="utf-8")
        # os.replace is atomic on Windows & POSIX, but on Windows a transient
        # share-violation (antivirus/search-indexer briefly holding the target or
        # the temp file) surfaces as PermissionError/WinError 5. Retry a few times
        # before giving up so those momentary locks don't look like a failed flush.
        # Still fail-closed: after the retries are exhausted the error propagates.
        for attempt in range(5):
            try:
                os.replace(tmp, self._path)
                return
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.01)

    def get_portfolio(self) -> dict[str, Any]:
        """Return a deep copy so callers can never mutate broker state."""
        return copy.deepcopy(self._state)

    # ------------------------------------------------------------------ #
    # Daily-spend window
    # ------------------------------------------------------------------ #
    def _reset_daily_spend_if_stale(self) -> None:
        ds = self._state.get("daily_spend") or {}
        today = date.today().isoformat()
        if ds.get("date") != today:
            self._state["daily_spend"] = {"date": today, "spent": 0.0}

    # ------------------------------------------------------------------ #
    # Validation helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _to_units(units: Any) -> Decimal:
        """Coerce an order amount to a positive Decimal, or fail closed.

        Rejecting bad amounts here (before any state change) blocks zero/
        negative/NaN 'trades' that could otherwise mint cash or units.
        """
        # bool is an int subclass; never treat True/False as a quantity.
        if isinstance(units, bool) or not isinstance(units, (int, float, Decimal)):
            raise InvalidOrderError(f"amount must be a number, got {type(units).__name__}")
        if isinstance(units, float) and not math.isfinite(units):
            raise InvalidOrderError("amount must be finite")
        try:
            amt = Decimal(str(units)).quantize(UNIT_Q, rounding=ROUND_DOWN)
        except InvalidOperation as exc:  # pragma: no cover - guarded above
            raise InvalidOrderError(f"amount is not a valid decimal: {units!r}") from exc
        if not amt.is_finite() or amt <= 0:
            raise InvalidOrderError(f"amount must be positive, got {units!r}")
        return amt

    def _cash(self) -> Decimal:
        return Decimal(str(self._state["cash"])).quantize(CASH_Q)

    # ------------------------------------------------------------------ #
    # Pricing
    # ------------------------------------------------------------------ #
    def get_price(self, asset: str) -> Decimal:
        """Last price / NAV for an allow-listed asset, quantized to 2 dp.

        Unknown assets fail closed — the broker never invents a price.
        """
        if not isinstance(asset, str) or asset not in OFFLINE_PRICES:
            raise UnknownAssetError(f"asset not on allow-list: {asset!r}")
        if self._offline:
            self.last_price_source = "offline"
            return Decimal(OFFLINE_PRICES[asset]).quantize(CASH_Q)
        try:
            live = self._fetch_live(asset)
            if live is not None and live.is_finite() and live > 0:
                self.last_price_source = "live"
                return live.quantize(CASH_Q)
        except Exception:
            pass  # any network/parse failure -> deterministic offline fallback
        # Reached only in live mode when the fetch failed or returned nothing:
        # record that this quote is a fallback so the CLI can warn before confirm.
        self.last_price_source = "fallback"
        self.fallback_used = True
        return Decimal(OFFLINE_PRICES[asset]).quantize(CASH_Q)

    def reset_quotes(self) -> None:
        """Clear the fallback tracker before a new trade is priced, so a warning
        reflects only THIS trade's quotes (both legs of a switch), not an earlier
        one. ``last_price_source`` is left alone — it is purely the last quote."""
        self.fallback_used = False

    def _resolve_price(self, asset: str, price: Number | None) -> Decimal:
        """Price to fill at: a caller-supplied approved price, else a fresh quote.

        When the policy engine hands us the price bound into a user-approved token,
        we MUST fill at exactly that price rather than re-fetching (a re-fetch could
        return a moved quote and silently change what the human approved). The
        asset allow-list is still enforced even when a price is supplied, so a
        bound price can never execute against an unknown asset.
        """
        if price is None:
            return self.get_price(asset)
        if not isinstance(asset, str) or asset not in OFFLINE_PRICES:
            raise UnknownAssetError(f"asset not on allow-list: {asset!r}")
        return Decimal(str(price)).quantize(CASH_Q)

    def _fetch_live(self, asset: str) -> Decimal | None:
        if _MF_RE.match(asset):
            resp = requests.get(f"https://api.mfapi.in/mf/{asset}", timeout=_HTTP_TIMEOUT)
            resp.raise_for_status()
            nav = resp.json()["data"][0]["nav"]
            return Decimal(str(nav))
        if _STOCK_RE.match(asset):
            import yfinance as yf  # imported lazily so offline runs never need it

            last = yf.Ticker(asset).fast_info.get("last_price")
            if last is None:
                hist = yf.Ticker(asset).history(period="1d")
                if not hist.empty:
                    last = float(hist["Close"].iloc[-1])
            return Decimal(str(last)) if last is not None else None
        return None  # unreachable: allow-list only holds stocks and MF codes

    # ------------------------------------------------------------------ #
    # Internal leg primitives (operate on in-memory state, never flush)
    # ------------------------------------------------------------------ #
    def _apply_buy(self, asset: str, amt: Decimal, price: Number | None = None) -> dict[str, Any]:
        px = self._resolve_price(asset, price)  # raises UnknownAssetError before any change
        gross = (amt * px).quantize(CASH_Q, rounding=ROUND_HALF_UP)
        cash = self._cash()
        if gross > cash:  # exact Decimal compare -> no false rejects from drift
            raise InsufficientFundsError(f"need ₹{gross}, have ₹{cash}")

        holding = self._state["holdings"].get(asset)
        old_units = Decimal(str(holding["units"])) if holding else Decimal("0")
        old_avg = Decimal(str(holding["avg_cost"])) if holding else Decimal("0")
        new_units = (old_units + amt).quantize(UNIT_Q)
        new_avg = ((old_units * old_avg + gross) / new_units).quantize(CASH_Q)

        self._state["cash"] = float((cash - gross).quantize(CASH_Q))
        self._state["holdings"][asset] = {"units": float(new_units), "avg_cost": float(new_avg)}
        spent = Decimal(str(self._state["daily_spend"]["spent"]))
        self._state["daily_spend"]["spent"] = float((spent + gross).quantize(CASH_Q))
        return self._record("BUY", asset, amt, px, gross, "FILLED")

    def _apply_sell(self, asset: str, amt: Decimal, price: Number | None = None) -> dict[str, Any]:
        px = self._resolve_price(asset, price)  # raises UnknownAssetError before any change
        holding = self._state["holdings"].get(asset)
        held = Decimal(str(holding["units"])) if holding else Decimal("0")
        if amt > held:
            raise InsufficientHoldingsError(f"need {amt} units, hold {held}")

        gross = (amt * px).quantize(CASH_Q, rounding=ROUND_HALF_UP)
        remaining = (held - amt).quantize(UNIT_Q)
        if remaining == 0:
            del self._state["holdings"][asset]
        else:
            self._state["holdings"][asset]["units"] = float(remaining)
        # Sales credit cash (so a switch's proceeds can fund the buy leg).
        self._state["cash"] = float((self._cash() + gross).quantize(CASH_Q))
        return self._record("SELL", asset, amt, px, gross, "FILLED")

    def _record(self, action: str, asset: str, amt: Decimal, px: Decimal,
                gross: Decimal, status: str) -> dict[str, Any]:
        order = {
            "order_id": uuid.uuid4().hex,
            "ts": datetime.now(IST).isoformat(),
            "action": action,
            "asset": asset,
            "units": float(amt),
            "price": float(px),
            "gross": float(gross),
            "status": status,
        }
        self._state["order_book"].append(order)
        return order

    # ------------------------------------------------------------------ #
    # Public operations
    # ------------------------------------------------------------------ #
    def buy(self, asset: str, units: Number, *, price: Number | None = None) -> OrderResult:
        self._reset_daily_spend_if_stale()
        amt = self._to_units(units)
        order = self._apply_buy(asset, amt, price)
        self._flush()
        return OrderResult(**order)

    def sell(self, asset: str, units: Number, *, price: Number | None = None) -> OrderResult:
        self._reset_daily_spend_if_stale()
        amt = self._to_units(units)
        order = self._apply_sell(asset, amt, price)
        self._flush()
        return OrderResult(**order)

    def switch(
        self,
        source_asset: str,
        target_asset: str,
        units: Number,
        *,
        source_price: Number | None = None,
        target_price: Number | None = None,
    ) -> OrderResult:
        """Sell ``units`` of source, then buy target with the proceeds.

        ``source_price``/``target_price`` are the prices bound into an approved
        token; when given, each leg fills at exactly that price (no re-fetch), so a
        quote moving between approval and execution cannot change the trade. When
        omitted (a direct caller), each leg fetches a fresh quote.

        All-or-nothing: if the buy leg fails for ANY reason, the pre-switch
        state is restored exactly and a single REJECTED order is logged. The
        portfolio is flushed once, so disk never holds a half-done switch.
        """
        self._reset_daily_spend_if_stale()
        amt = self._to_units(units)
        snapshot = copy.deepcopy(self._state)
        try:
            sell_leg = self._apply_sell(source_asset, amt, source_price)
            proceeds = Decimal(str(sell_leg["gross"]))
            target_px = self._resolve_price(target_asset, target_price)  # raises if unknown
            target_units = (proceeds / target_px).quantize(UNIT_Q, rounding=ROUND_DOWN)
            if target_units <= 0:
                raise InvalidOrderError("switch proceeds too small to buy any target units")
            buy_leg = self._apply_buy(target_asset, target_units, target_px)
        except BrokerError:
            # Roll back every mutation, then log one REJECTED audit entry.
            self._state = snapshot
            self._record("SWITCH", target_asset, amt, Decimal("0"), Decimal("0"), "REJECTED")
            self._flush()
            raise
        self._flush()
        return OrderResult(**buy_leg)
