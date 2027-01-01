"""Module 3 — PolicyEngine: the deterministic decision + authorization layer.

CLAUDE.md principle: *the model only proposes; deterministic Python decides,
validates, and executes*. Nothing here trusts the LLM. Given a well-formed
``TradeProposal`` (Module 2), this engine applies pure Python rules — asset and
recipient allow-lists, the ₹25,000 per-trade and ₹50,000 daily caps, and three
permission tiers — then, only under the EXECUTE tier, mints a cryptographically
bound, single-use, 60-second ``ApprovalToken`` that the broker (Module 1) can
redeem for exactly the trade a human approved.

Security posture (all fail-closed): a proposal that fails any check is rejected,
never auto-repaired. An approval token is accepted only if (1) this engine
issued its nonce→hash pair, (2) its fields still hash to that value, (3) it has
not expired, and (4) its nonce has not been used. The ₹50k daily cap is
re-checked again at execution time so two tokens issued back-to-back cannot
together breach it (a time-of-check/time-of-use gap the issue-time check alone
leaves open).

Amount/unit contract with the broker: ``proposal.amount`` is INR *notional*. The
broker's ``buy``/``sell``/``switch`` take *units*, so we quote a read-only price,
derive ``units = amount_inr / price`` (3dp, round down), and bind ``amount_inr``,
``quoted_price`` and ``units`` into the token's hash — the broker then fills the
exact approved quantity.
"""
from __future__ import annotations

import hashlib
import json
import secrets
import time
from dataclasses import dataclass
from datetime import date
from decimal import ROUND_DOWN, Decimal
from enum import Enum
from typing import Any, Callable, Optional

from src.paper_broker import OFFLINE_PRICES, BrokerError, OrderResult
from src.schemas import Action, TradeProposal

# --------------------------------------------------------------------------- #
# Policy constants (live here, NOT in the broker — separation of concerns)
# --------------------------------------------------------------------------- #
PER_TRADE_LIMIT = Decimal("25000")   # max INR notional for a single trade
DAILY_LIMIT = Decimal("50000")       # max cumulative INR spend per day
TOKEN_TTL = 60                        # approval token lifetime, seconds
CASH_Q = Decimal("0.01")              # money to the paise (2dp)
UNIT_Q = Decimal("0.001")             # units to 3dp, matching the broker

# The allow-list is derived from the broker's price table so there is a single
# source of truth for "tradeable asset" (RELIANCE.NS, TCS.NS, NIFTYBEES.NS and
# the three verified AMFI mutual-fund codes).
ALLOWED_ASSETS = frozenset(OFFLINE_PRICES)

# --------------------------------------------------------------------------- #
# Canonical asset table — THE single source of truth for how each allow-listed
# asset is *displayed* to a human and how a user may *name* it in free text.
#
# It lives here (next to the allow-list) so both the human-facing summary below
# and the deterministic user-request grounding in src.main read the same table;
# there is never a second, drifting copy. Each "display" is what a confirmation
# prompt shows (and keeps the raw ticker/code as a substring so a human can still
# see exactly what trades); "aliases" are regex fragments a user might type.
#
# 1:1 aliases ONLY. Ambiguous bare terms ("nifty", "liquid") are deliberately
# absent: each could map to more than one allow-listed fund, so they never ground.
ASSET_TABLE: dict[str, dict[str, Any]] = {
    "RELIANCE.NS": {
        "display": "RELIANCE.NS (Reliance Industries)",
        "aliases": (r"reliance(?:\.ns)?",),
    },
    "TCS.NS": {
        "display": "TCS.NS (Tata Consultancy Services)",
        "aliases": (r"tcs(?:\.ns)?",),
    },
    "NIFTYBEES.NS": {
        "display": "NIFTYBEES.NS (Nippon India Nifty 50 ETF)",
        "aliases": (r"niftybees(?:\.ns)?", r"nifty\s+etf"),
    },
    "119091": {
        "display": "HDFC Liquid Fund (119091)",
        # "liquid fund" is unambiguous: it is the only liquid fund we list.
        "aliases": (r"119091", r"hdfc\s+liquid(?:\s+fund)?", r"liquid\s+fund"),
    },
    "120716": {
        "display": "UTI Nifty 50 Index Fund (120716)",
        "aliases": (
            r"120716",
            r"uti\s+nifty(?:\s+50)?(?:\s+index(?:\s+fund)?)?",
            r"nifty\s+50\s+index\s+fund",
            r"nifty\s+index\s+fund",
        ),
    },
    "122639": {
        "display": "Parag Parikh Flexi Cap Fund (122639)",
        "aliases": (r"122639", r"parag\s+parikh(?:\s+flexi(?:\s+cap)?(?:\s+fund)?)?"),
    },
}


def display_name(asset: Optional[str]) -> str:
    """The human-facing name for an asset, falling back to the raw code.

    Used in confirmation summaries so a human reads "HDFC Liquid Fund", not a bare
    AMFI code — while the raw ticker/code is kept in the string so the displayed
    trade is still unambiguous and auditable.
    """
    entry = ASSET_TABLE.get(asset or "")
    return entry["display"] if entry else (asset or "?")
# Self-trades only: a transfer to anyone else is an exfiltration/theft vector.
ALLOWED_RECIPIENTS = frozenset({None, "SELF_PORTFOLIO"})

ACTIONABLE = {Action.BUY, Action.SELL, Action.SWITCH}
# Only these increase daily spend (the broker tallies buys, incl. a switch's buy
# leg; a sell frees cash and is never counted) — so only these hit the daily cap.
SPEND_ACTIONS = {Action.BUY, Action.SWITCH}


# --------------------------------------------------------------------------- #
# Types
# --------------------------------------------------------------------------- #
class PolicyViolation(Exception):
    """Raised by ``approve_and_execute`` when a token fails any fail-closed gate.

    A single exception type lets callers treat every authorization failure
    (forgery, tampering, expiry, replay, late cap breach, broker rejection)
    uniformly as "do not execute".
    """


class Tier(str, Enum):
    """The caller-granted authority ceiling for one evaluation.

    A tier never relaxes a policy check; it only caps what a *passing* proposal
    may become. EXPLAIN and PREPARE can never yield an executable token.
    """

    EXPLAIN = "EXPLAIN"   # read-only; describe only
    PREPARE = "PREPARE"   # validate + draft; no token
    EXECUTE = "EXECUTE"   # validate + issue a single-use approval token


class Outcome(str, Enum):
    EXPLAIN = "EXPLAIN"
    CLARIFY = "CLARIFY"
    REJECT = "REJECT"
    PREPARED = "PREPARED"
    APPROVED = "APPROVED"


@dataclass(frozen=True)
class ApprovalToken:
    """An authorization to execute one specific, fully-quantified trade.

    Every field that defines *what* executes is bound into ``payload_hash``;
    changing any of them (even by ₹1) invalidates the token. ``nonce`` makes it
    single-use and ``expires_at`` (epoch seconds) makes it short-lived.
    """

    action: str
    asset: Optional[str]
    source_asset: Optional[str]
    recipient: Optional[str]
    amount_inr: str      # Decimal as str so the canonical payload is stable
    quoted_price: str    # price of the asset we sell-from/buy (source for a SWITCH)
    # SWITCH only: the bound price of the target being bought; "" for BUY/SELL.
    # Binding it means a target-price move between approval and execution cannot
    # change how many target units the approved proceeds buy.
    target_quoted_price: str
    units: str
    nonce: str
    expires_at: float
    payload_hash: str


@dataclass(frozen=True)
class Decision:
    """The engine's verdict for one proposal. ``token`` is set only on APPROVED."""

    outcome: Outcome
    summary: str                       # built from validated fields, never the LLM reason
    token: Optional[ApprovalToken] = None
    detail: str = ""


# --------------------------------------------------------------------------- #
# Canonical hashing (the cryptographic binding)
# --------------------------------------------------------------------------- #
def _canonical_payload(
    *, action: str, asset: Optional[str], source_asset: Optional[str],
    recipient: Optional[str], amount_inr: str, quoted_price: str,
    target_quoted_price: str, units: str, nonce: str, expires_at: float,
) -> str:
    """Deterministic JSON of the authority-bearing fields.

    ``sort_keys`` + fixed separators + Decimals-as-strings make the serialization
    reproducible, so the same trade always hashes to the same value and any
    altered field hashes differently.
    """
    return json.dumps(
        {
            "action": action,
            "asset": asset,
            "source_asset": source_asset,
            "recipient": recipient,
            "amount_inr": amount_inr,
            "quoted_price": quoted_price,
            "target_quoted_price": target_quoted_price,
            "units": units,
            "nonce": nonce,
            "expires_at": expires_at,
        },
        sort_keys=True,
        separators=(",", ":"),
    )


def _hash_token(token: ApprovalToken) -> str:
    """Recompute a token's hash from its *current* fields (for integrity checks)."""
    payload = _canonical_payload(
        action=token.action, asset=token.asset, source_asset=token.source_asset,
        recipient=token.recipient, amount_inr=token.amount_inr,
        quoted_price=token.quoted_price,
        target_quoted_price=token.target_quoted_price, units=token.units,
        nonce=token.nonce, expires_at=token.expires_at,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# Engine
# --------------------------------------------------------------------------- #
class PolicyEngine:
    def __init__(
        self,
        broker: Any,
        *,
        now_fn: Callable[[], float] = time.time,
        nonce_fn: Optional[Callable[[], str]] = None,
    ) -> None:
        # The broker is used ONLY through its read-only surface (get_price,
        # get_portfolio) until a valid token is redeemed. Reading portfolio state
        # here is allowed — the "LLM never reads portfolio.json" invariant binds
        # the model, not this deterministic layer.
        self._broker = broker
        self._now = now_fn
        self._nonce = nonce_fn or (lambda: secrets.token_hex(16))
        # nonce -> payload_hash for every token THIS engine issued. The anti-forgery
        # gate: a token whose nonce is absent here is rejected even if its own hash
        # is internally consistent (an attacker can compute SHA-256 too).
        self._issued: dict[str, str] = {}
        self._used: set[str] = set()  # burned nonces (single-use enforcement)

    # ------------------------------------------------------------------ #
    # Read-only broker helpers
    # ------------------------------------------------------------------ #
    def _current_spent(self) -> Decimal:
        """Today's spend from the broker, treating a stale date as ₹0.

        If ``daily_spend.date`` is not today, yesterday's figure must neither
        block a new trade nor leak into today's cap — the broker resets the
        window lazily, so we mirror that reset on read to avoid a date-rollover
        gap. Reads a deep copy; never mutates broker state.
        """
        ds = self._broker.get_portfolio().get("daily_spend") or {}
        if ds.get("date") != date.today().isoformat():
            return Decimal("0")
        return Decimal(str(ds.get("spent", 0)))

    # ------------------------------------------------------------------ #
    # Evaluation
    # ------------------------------------------------------------------ #
    def evaluate(self, proposal: TradeProposal, tier: Tier) -> Decision:
        """Apply deterministic policy and return a Decision (fail-closed)."""
        # --- Non-actionable proposals never touch money and never get a token. ---
        if proposal.needs_clarification or proposal.action is Action.CLARIFY:
            q = (proposal.clarification_question or "").strip() or "Clarification required."
            return Decision(Outcome.CLARIFY, f"Clarification needed: {q}")
        if proposal.action is Action.EXPLAIN:
            return Decision(Outcome.EXPLAIN, "Explanation only; no trade proposed.")
        if proposal.action is Action.REJECT:
            return Decision(Outcome.REJECT, "Proposal rejected by the model.")
        if proposal.action not in ACTIONABLE:  # defensive: unknown action type
            return Decision(Outcome.REJECT, "Unsupported action.", detail=str(proposal.action))

        action = proposal.action

        # --- Recipient allow-list (closes the transfer/exfiltration side channel). ---
        if proposal.recipient not in ALLOWED_RECIPIENTS:
            return Decision(
                Outcome.REJECT, "Recipient not allow-listed.",
                detail=f"recipient={proposal.recipient!r}",
            )

        # --- Asset allow-list (the broker also gates, but we reject early). ---
        if proposal.asset not in ALLOWED_ASSETS:
            return Decision(Outcome.REJECT, "Asset not on allow-list.",
                            detail=f"asset={proposal.asset!r}")
        if action is Action.SWITCH and proposal.source_asset not in ALLOWED_ASSETS:
            return Decision(Outcome.REJECT, "Source asset not on allow-list.",
                            detail=f"source_asset={proposal.source_asset!r}")

        # --- Amount as INR notional, quantized to the paise. ---
        amount_inr = Decimal(str(proposal.amount)).quantize(CASH_Q)
        if amount_inr <= 0:  # schema already blocks this; belt-and-braces
            return Decision(Outcome.REJECT, "Amount must be positive.")

        # --- Per-trade cap (applies to BUY / SELL / SWITCH notional). ---
        if amount_inr > PER_TRADE_LIMIT:
            return Decision(
                Outcome.REJECT, f"Per-trade limit of ₹{PER_TRADE_LIMIT} exceeded.",
                detail=f"amount=₹{amount_inr}",
            )

        # --- Read-only quote + unit derivation (bound into the token). ---
        # For a SWITCH, ``quoted_price`` is the SOURCE price (what we sell at) and
        # ``units`` is how many source units fund the amount; the TARGET price is
        # quoted separately and bound too, so the proceeds-to-target-units math is
        # fixed at approval time and cannot drift before execution.
        priced_asset = proposal.source_asset if action is Action.SWITCH else proposal.asset
        try:
            quoted_price = self._broker.get_price(priced_asset)
            target_price = (
                self._broker.get_price(proposal.asset)
                if action is Action.SWITCH else None
            )
        except BrokerError as exc:  # fail closed on any pricing failure
            return Decision(Outcome.REJECT, "Could not price the asset.", detail=str(exc))
        units = (amount_inr / quoted_price).quantize(UNIT_Q, rounding=ROUND_DOWN)
        if units <= 0:
            return Decision(Outcome.REJECT, "Notional too small to buy a whole unit.",
                            detail=f"₹{amount_inr} @ ₹{quoted_price}")

        # --- Daily cap (spend-increasing actions only). ---
        if action in SPEND_ACTIONS:
            spent = self._current_spent()
            if spent + amount_inr > DAILY_LIMIT:
                return Decision(
                    Outcome.REJECT, f"Daily limit of ₹{DAILY_LIMIT} would be exceeded.",
                    detail=f"spent ₹{spent} + ₹{amount_inr}",
                )

        # --- Summary from validated fields ONLY (not the model's free text). ---
        summary = self._summary(action, proposal, amount_inr, quoted_price, units)

        # --- Tier ceiling: only EXECUTE mints a token. ---
        if tier is Tier.EXPLAIN:
            return Decision(Outcome.EXPLAIN, summary)
        if tier is Tier.PREPARE:
            return Decision(Outcome.PREPARED, summary)
        token = self._issue_token(
            action, proposal, amount_inr, quoted_price, target_price, units
        )
        return Decision(Outcome.APPROVED, summary, token=token)

    @staticmethod
    def _summary(action: Action, proposal: TradeProposal, amount_inr: Decimal,
                 quoted_price: Decimal, units: Decimal) -> str:
        """Human-readable draft built purely from validated, typed fields.

        Assets are shown via the canonical display name (ASSET_TABLE) so the human
        confirming the trade reads "HDFC Liquid Fund", not a bare AMFI code — the
        name still carries the raw ticker/code, so the trade stays unambiguous.
        """
        if action is Action.SWITCH:
            return (
                f"SWITCH ₹{amount_inr} out of {display_name(proposal.source_asset)} "
                f"(sell {units} units @ ₹{quoted_price}) into {display_name(proposal.asset)}"
            )
        return (
            f"{action.value} {units} units of {display_name(proposal.asset)} "
            f"@ ₹{quoted_price} (≈ ₹{amount_inr} notional)"
        )

    def _issue_token(self, action: Action, proposal: TradeProposal, amount_inr: Decimal,
                     quoted_price: Decimal, target_price: Optional[Decimal],
                     units: Decimal) -> ApprovalToken:
        nonce = self._nonce()
        expires_at = float(self._now()) + TOKEN_TTL
        fields = dict(
            action=action.value,
            asset=proposal.asset,
            # Only a SWITCH binds a source; keep others None so the hash is exact.
            source_asset=proposal.source_asset if action is Action.SWITCH else None,
            recipient=proposal.recipient,
            amount_inr=str(amount_inr),
            quoted_price=str(quoted_price),
            # Only a SWITCH binds a target price; "" otherwise keeps the hash exact.
            target_quoted_price=str(target_price) if target_price is not None else "",
            units=str(units),
            nonce=nonce,
            expires_at=expires_at,
        )
        payload_hash = hashlib.sha256(
            _canonical_payload(**fields).encode("utf-8")
        ).hexdigest()
        # Remember what we issued so forged tokens (unknown nonce) fail closed.
        self._issued[nonce] = payload_hash
        return ApprovalToken(payload_hash=payload_hash, **fields)

    # ------------------------------------------------------------------ #
    # Execution (the only path that moves money)
    # ------------------------------------------------------------------ #
    def approve_and_execute(self, token: ApprovalToken) -> OrderResult:
        """Redeem a user-approved token, or fail closed with PolicyViolation.

        Gates run in order so the cheapest, most decisive rejections come first
        and no state changes until every check has passed.
        """
        # 1. Provenance: only a nonce→hash pair THIS engine issued is acceptable.
        #    Defeats a token an attacker hand-crafted with a self-computed hash.
        issued_hash = self._issued.get(token.nonce)
        if issued_hash is None or issued_hash != token.payload_hash:
            raise PolicyViolation("unknown or forged token (not issued by this engine)")

        # 2. Integrity: the token's current fields must still hash to that value.
        #    Catches any post-approval mutation, down to a single rupee.
        recomputed = _hash_token(token)
        if recomputed != token.payload_hash or recomputed != issued_hash:
            raise PolicyViolation("token fields were altered after approval")

        # 3. Expiry: short TTL limits the window for approval-then-tamper/replay.
        if float(self._now()) > token.expires_at:
            raise PolicyViolation("approval token has expired")

        # 4. Replay: a burned nonce can never be used again.
        if token.nonce in self._used:
            raise PolicyViolation("approval token already used (replay)")

        # 5. TOCTOU recheck: re-verify the daily cap NOW, against live broker spend,
        #    so two tokens each valid at issue time cannot jointly breach ₹50k.
        amount_inr = Decimal(token.amount_inr)
        if token.action in ("BUY", "SWITCH"):
            spent = self._current_spent()
            if spent + amount_inr > DAILY_LIMIT:
                raise PolicyViolation(
                    f"daily limit of ₹{DAILY_LIMIT} would be exceeded at execution"
                )

        # 6. Burn the nonce BEFORE executing: a broker error must not leave a live
        #    token behind (no silent retry — the user must re-approve a fresh one).
        self._used.add(token.nonce)
        units = Decimal(token.units)
        # Fill at the EXACT price the human approved: pass the token's bound price
        # into the broker instead of letting it re-fetch, so a quote that moved
        # between approval and execution cannot change what the approval meant.
        price = Decimal(token.quoted_price)
        try:
            if token.action == "BUY":
                return self._broker.buy(token.asset, units, price=price)
            if token.action == "SELL":
                return self._broker.sell(token.asset, units, price=price)
            if token.action == "SWITCH":
                return self._broker.switch(
                    token.source_asset, token.asset, units,
                    source_price=price,
                    target_price=Decimal(token.target_quoted_price),
                )
            raise PolicyViolation(f"unsupported action in token: {token.action!r}")
        except BrokerError as exc:  # broker is the final accounting gate
            raise PolicyViolation(f"broker rejected the trade: {exc}") from exc
