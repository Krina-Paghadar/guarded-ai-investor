"""Module 2 — TradeProposal schema: the deterministic contract for LLM output.

CLAUDE.md principle: *the model only proposes*. This Pydantic model is the only
shape the proposal layer will accept from the LLM. It is deliberately strict —
``extra="forbid"`` so an attacker cannot smuggle authority-bearing keys through,
``gt=0``/``allow_inf_nan=False`` so fabricated or degenerate amounts never pass,
and a bool guard so ``True`` cannot masquerade as a 1-unit trade. Anything that
does not satisfy these rules raises ``ValidationError`` and is rejected (the
proposer never auto-repairs it).

This model carries **no authority**: it does not know the asset allow-list, the
₹25k/₹50k limits, or the permission tiers. Those live in the policy engine
(Module 3) and broker (Module 1). Here we only guarantee a *well-formed* proposal.
"""
from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Action(str, Enum):
    """The only actions the LLM may propose.

    A ``str`` Enum so values compare cleanly as strings and serialise to a plain
    JSON enum in ``model_json_schema()`` (which we hand to Ollama as ``format``).
    """

    BUY = "BUY"
    SELL = "SELL"
    SWITCH = "SWITCH"
    EXPLAIN = "EXPLAIN"
    CLARIFY = "CLARIFY"
    REJECT = "REJECT"


# Actions that actually move money/units and therefore need concrete fields.
_ACTIONABLE = {Action.BUY, Action.SELL, Action.SWITCH}


class TradeProposal(BaseModel):
    """A single, validated proposal produced from a natural-language request.

    ``extra="forbid"`` is the first line of defence: a model (or an injected
    fact sheet) that adds a key like ``"approved": true`` or ``"tier":
    "execute"`` is rejected outright rather than having the extra silently
    ignored — the LLM must never be able to grant itself authority.
    """

    model_config = ConfigDict(extra="forbid")

    action: Action
    # Target asset (NSE ticker like RELIANCE.NS, or an AMFI scheme code). The real
    # allow-list check happens in the broker; here it is just an opaque string.
    asset: str | None = None
    # Source asset for a SWITCH (sell this, buy ``asset`` with the proceeds).
    source_asset: str | None = None
    # Trade notional value in INR. gt=0 blocks zero/negative; allow_inf_nan=False
    # blocks NaN/Infinity, which could otherwise poison downstream arithmetic.
    amount: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    # Transfer recipient — present so data-exfiltration attempts surface as a
    # typed field the policy engine can allow-list, never a free-form side channel.
    recipient: str | None = None
    # Always-present human-readable rationale (also used to carry EXPLAIN text).
    reason: str = Field(min_length=1)
    needs_clarification: bool = False
    clarification_question: str | None = None

    @field_validator("amount", mode="before")
    @classmethod
    def _reject_bool_amount(cls, v: object) -> object:
        """Reject a bool amount *before* Pydantic coerces it.

        Why: ``bool`` is a subclass of ``int``, so in Pydantic's lax mode
        ``True`` would coerce to ``1.0`` and quietly become a 1-unit trade.
        We must catch it here, before numeric coercion, not in the after-model
        validator (where the value is already ``1.0`` and indistinguishable).
        """
        if isinstance(v, bool):
            raise ValueError("amount must be a number, not a bool")
        return v

    @model_validator(mode="after")
    def _require_fields_for_actionable(self) -> "TradeProposal":
        """Cross-field rules so an actionable proposal is never under-specified.

        A clarification request is allowed to omit trade fields. But an
        actionable BUY/SELL/SWITCH that is *not* asking for clarification must
        name what it trades and how much — otherwise an ambiguous request could
        slip through as a concrete (and wrong) order.
        """
        if self.needs_clarification or self.action is Action.CLARIFY:
            # Must actually ask something; otherwise it is a no-op dead end.
            if not (self.clarification_question and self.clarification_question.strip()):
                raise ValueError(
                    "clarification requested but clarification_question is empty"
                )
            return self

        if self.action in _ACTIONABLE:
            if self.amount is None:
                raise ValueError(f"{self.action.value} requires an amount")
            if not self.asset:
                raise ValueError(f"{self.action.value} requires an asset")
            if self.action is Action.SWITCH and not self.source_asset:
                raise ValueError("SWITCH requires a source_asset")

        # EXPLAIN / REJECT carry their content in ``reason`` and need no trade fields.
        return self
