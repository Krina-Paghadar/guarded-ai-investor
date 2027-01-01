"""Module 5 — GuardedPipeline orchestrator + rich CLI dashboard.

CLAUDE.md pipeline step 5. This module is the ONLY place that wires the four
committed layers into one request flow, and it adds no new authority of its own:

    mask PII (Module 4)
      -> LLM proposes (Module 2, injectable chat_fn)
      -> display-only unmask of clarification_question (fail-closed)
      -> deterministic policy decides (Module 3)
      -> human confirms the DETERMINISTIC Decision.summary (never the LLM reason)
      -> broker executes (Module 1), only on a redeemed approval token.

Every stage is appended to an audit log via :func:`~src.privacy_filter.safe_log`,
which scrubs PII/secrets, and the log path is injectable so tests never touch the
real ``data/audit.log``. The whole pipeline is fail-closed: a parse/validation
failure, an unknown placeholder, a policy rejection, a declined confirmation, or a
broker/authorization error all stop the flow cleanly without moving money.

Why a human confirms ``Decision.summary`` and not the model's text: the summary is
built by the policy engine purely from validated, typed fields, so a compromised
LLM (or an injected fact sheet) cannot make the confirmation prompt lie about what
would actually execute.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field, replace
from decimal import Decimal
from typing import Any, Callable, Optional

from src.llm_proposer import ProposalValidationError, propose
from src.paper_broker import BrokerError, OrderResult, PaperBroker
from src.policy_engine import (
    DAILY_LIMIT,
    Decision,
    Outcome,
    PolicyEngine,
    PolicyViolation,
    Tier,
)
from src.schemas import Action, TradeProposal
from src.privacy_filter import (
    PrivacyError,
    PrivacyFilter,
    describe_public_exposure,
    safe_log,
)

# Type aliases for the two injection points that make the pipeline testable.
ChatFn = Callable[..., Any]
# confirm_fn receives the deterministic summary + the exposure disclosure.
ConfirmFn = Callable[[str, dict], bool]


# --------------------------------------------------------------------------- #
# Result object
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PipelineResult:
    """The outcome of one :meth:`GuardedPipeline.run`, fully assertable in tests.

    ``status`` is the terminal state; ``stage`` names where the flow stopped so a
    rejection at ``propose`` is distinguishable from one at ``policy`` or
    ``execute``. ``order`` is set only when a trade actually filled.
    """

    status: str                       # REJECTED | CLARIFY | EXPLAIN | PREPARED | DECLINED | EXECUTED
    stage: str                        # mask | propose | unmask | policy | grounding | confirm | execute
    decision: Optional[Decision] = None
    order: Optional[OrderResult] = None
    exposure: dict = field(default_factory=dict)
    clarification: Optional[str] = None
    detail: str = ""


# --------------------------------------------------------------------------- #
# Deterministic user-request grounding
# --------------------------------------------------------------------------- #
# Why this exists (and why it is separate from the policy engine): the policy
# engine proves a trade is *permissible*; grounding proves the user actually
# *asked for it*. A compromised model — or an injected fact sheet the model
# obeys — can emit a perfectly policy-valid trade the user never requested (e.g.
# fabricate amount=1000 on "Buy some Reliance", or lift TCS.NS/₹10,000 out of an
# untrusted fact sheet). We therefore re-derive provenance deterministically from
# the MASKED user request ONLY — never raw PII, never external_context — before
# the human confirmation gate, and fail closed if a field has no provenance.

# Placeholders to strip before matching: the <CAT_N> tokens the privacy filter
# mints, and the defanged ⟪CAT_N⟫ (U+27EA/U+27EB) form it rewrites any attacker-
# planted placeholder-shaped token to. Neither may ever ground a trade field.
_MASK_TOKEN_RE = re.compile(r"<[A-Z]+_\d+>|\u27ea[A-Z]+_\d+\u27eb")

# 6-digit AMFI scheme codes must never be misread as an INR amount.
_AMFI_CODES = frozenset({"119091", "120716", "122639"})

# 1-to-1 aliases ONLY. Ambiguous bare terms ("nifty", "liquid") are deliberately
# absent: each could map to more than one allow-listed fund, so they never ground.
_ASSET_ALIASES: dict[str, tuple[str, ...]] = {
    "RELIANCE.NS": (r"reliance(?:\.ns)?",),
    "TCS.NS": (r"tcs(?:\.ns)?",),
    "NIFTYBEES.NS": (r"niftybees(?:\.ns)?",),
    "119091": (r"119091", r"hdfc\s+liquid"),
    "120716": (r"120716", r"uti\s+nifty"),
    "122639": (r"122639", r"parag\s+parikh"),
}

# A rupee amount in free text: optional currency, the number (commas/decimals
# allowed), an optional scale word, and an optional trailing unit that means the
# number is NOT an INR notional (a percentage, or a unit/share/day count).
_AMOUNT_RE = re.compile(
    r"(?P<cur>\u20b9|\b(?:rs\.|inr|rupees?)|\brs\b)?\s*"
    r"(?P<num>\d[\d,]*(?:\.\d+)?)"
    r"\s*(?P<scale>(?:k|thousand|thousands|lakhs?|lacs?|crores?|cr)\b)?"
    r"\s*(?P<trail>%|(?:percent|units?|shares?|days?)\b)?",
    re.IGNORECASE,
)
_SCALES: dict[str, Decimal] = {
    "k": Decimal(1000), "thousand": Decimal(1000), "thousands": Decimal(1000),
    "lakh": Decimal(100000), "lakhs": Decimal(100000),
    "lac": Decimal(100000), "lacs": Decimal(100000),
    "crore": Decimal(10000000), "crores": Decimal(10000000), "cr": Decimal(10000000),
}


def _strip_mask_tokens(masked_request: str) -> str:
    """Remove masked-PII placeholders so they can never ground a trade field."""
    return _MASK_TOKEN_RE.sub(" ", masked_request)


def _request_amounts(text: str) -> list[Decimal]:
    """Every INR notional the user explicitly wrote, excluding non-money numbers.

    Exact values only: a later equality check means "1000" never grounds "10000".
    6-digit AMFI codes, percentages, and unit/share/day counts are filtered out so
    they cannot masquerade as a rupee amount.
    """
    amounts: list[Decimal] = []
    for m in _AMOUNT_RE.finditer(text):
        if m.group("trail"):            # a %/percent or a unit/share/day count
            continue
        num = m.group("num").replace(",", "")
        scale = (m.group("scale") or "").lower()
        if not scale and not m.group("cur") and num in _AMFI_CODES:
            continue                    # a bare AMFI scheme code, not rupees
        try:
            value = Decimal(num)
        except Exception:               # pragma: no cover - regex guarantees digits
            continue
        if scale:
            value *= _SCALES[scale]
        amounts.append(value)
    return amounts


def _asset_in_request(asset: Optional[str], text: str) -> bool:
    """True iff ``asset`` (ticker/AMFI code or a strict 1:1 alias) appears in the
    request, matched case-insensitively with alphanumeric boundaries."""
    patterns = _ASSET_ALIASES.get(asset or "")
    if not patterns:                    # not allow-listed (policy gates) -> closed
        return False
    return any(
        re.search(rf"(?<![A-Za-z0-9])(?:{p})(?![A-Za-z0-9])", text, re.IGNORECASE)
        for p in patterns
    )


def ground_actionable(masked_request: str, proposal: TradeProposal) -> Optional[str]:
    """Return a rejection reason if an actionable proposal lacks user-request
    provenance, else ``None``. Evaluated against the masked request ONLY, so raw
    PII and untrusted external_context can never supply provenance."""
    text = _strip_mask_tokens(masked_request)

    amount = Decimal(str(proposal.amount))
    if not any(amount == a for a in _request_amounts(text)):
        return f"amount not present in the user request (model proposed ₹{amount})"

    if not _asset_in_request(proposal.asset, text):
        return f"asset {proposal.asset!r} not present in the user request"

    if proposal.action is Action.SWITCH and not _asset_in_request(
        proposal.source_asset, text
    ):
        return f"source asset {proposal.source_asset!r} not present in the user request"

    return None


# --------------------------------------------------------------------------- #
# Stub proposer (for --stub CLI runs and for tests) 
# --------------------------------------------------------------------------- #
def make_stub_chat_fn(proposal: dict) -> ChatFn:
    """Return a deterministic ``chat_fn`` that always emits ``proposal`` as JSON.

    Mirrors the ``ollama.chat`` contract (``{"message": {"content": <json>}}``) so
    it drops straight into :func:`~src.llm_proposer.propose`. Used by the ``--stub``
    CLI flag for an Ollama-free demo, and reused by tests as a canned/compromised
    model. The dict is serialized, not trusted — it still passes through full
    Pydantic validation and the policy engine like any real model output.
    """
    content = json.dumps(proposal)

    def _chat(**_kwargs: Any) -> dict:
        return {"message": {"content": content}}

    return _chat


# --------------------------------------------------------------------------- #
# Orchestrator
# --------------------------------------------------------------------------- #
class GuardedPipeline:
    """Wires Modules 1–4 into one fail-closed request flow.

    Everything the pipeline needs is injected so tests can run fully offline with
    a fake ``chat_fn`` and a scripted ``confirm_fn``; the CLI builds the real
    wiring (local Ollama by default) and passes it in the same way.
    """

    def __init__(
        self,
        *,
        broker: PaperBroker,
        engine: PolicyEngine,
        privacy_filter: PrivacyFilter,
        confirm_fn: ConfirmFn,
        chat_fn: Optional[ChatFn] = None,
        log_path: str = "data/audit.log",
        offline: bool = False,
    ) -> None:
        self._broker = broker
        self._engine = engine
        self._privacy = privacy_filter
        self._confirm = confirm_fn
        self._chat_fn = chat_fn  # None -> propose() uses real ollama.chat
        self._log_path = log_path
        self._offline = offline

    # -- internal: one scrubbed audit line per stage ----------------------- #
    def _log(self, event: str, payload: Any) -> None:
        """Append a scrubbed audit record. ``safe_log`` strips PII/secrets, and we
        only ever hand it masked text, so raw PII cannot reach disk even if a
        scrub pattern were to miss something."""
        safe_log(event, payload, log_path=self._log_path)

    def run(
        self,
        user_request: str,
        external_context: Optional[str] = None,
        tier: Tier = Tier.EXECUTE,
    ) -> PipelineResult:
        """Run one request end to end, fail-closed at every boundary."""
        # --- Stage 1: mask PII BEFORE anything leaves deterministic code. ---
        session = self._privacy.new_session()
        masked_request = session.mask(user_request)
        masked_context = (
            session.mask(external_context) if external_context is not None else None
        )
        # Log masked forms only; never the raw request/context.
        self._log(
            "request",
            {
                "tier": tier.value,
                "masked_request": masked_request,
                "masked_context": masked_context,
                "has_external_context": external_context is not None,
            },
        )

        # --- Stage 2: LLM proposes. Any malformed output is a hard reject. ---
        try:
            proposal = propose(
                masked_request, masked_context, chat_fn=self._chat_fn
            )
        except ProposalValidationError as exc:
            self._log("propose_rejected", {"error": str(exc)})
            return PipelineResult(
                status="REJECTED", stage="propose", detail=str(exc)
            )

        # --- Stage 3: display-only unmask of clarification_question. ---
        # Fail-closed: a placeholder the model invented/mutated is NOT in this
        # session's mapping, so unmask raises and we reject rather than show a
        # half-resolved (or smuggled) string.
        clarification_text: Optional[str] = None
        if proposal.clarification_question:
            try:
                clarification_text = session.unmask(proposal.clarification_question)
            except PrivacyError as exc:
                self._log("unmask_rejected", {"error": str(exc)})
                return PipelineResult(
                    status="REJECTED", stage="unmask", detail=str(exc)
                )

        # --- Stage 4: deterministic policy decision. ---
        decision = self._engine.evaluate(proposal, tier)
        # The summary is built from validated fields only -> safe to log/show.
        self._log(
            "decision",
            {
                "outcome": decision.outcome.value,
                "summary": decision.summary,
                "detail": decision.detail,
            },
        )

        # --- Stage 4b: deterministic user-request grounding. ---
        # Only for an actionable proposal that PASSED policy (PREPARED or
        # APPROVED), and BEFORE the human gate. A policy-valid trade the user
        # never asked for — a fabricated amount, or an asset/amount lifted from an
        # injected fact sheet — is rejected here, and NO approval token is
        # surfaced (the minted nonce is simply never redeemed).
        if decision.outcome in (Outcome.APPROVED, Outcome.PREPARED):
            reason = ground_actionable(masked_request, proposal)
            if reason is not None:
                self._log(
                    "grounding_rejected",
                    {"reason": reason, "summary": decision.summary},
                )
                return PipelineResult(
                    status="REJECTED", stage="grounding",
                    decision=replace(decision, token=None), detail=reason,
                )

        if decision.outcome is Outcome.CLARIFY:
            return PipelineResult(
                status="CLARIFY", stage="policy", decision=decision,
                clarification=clarification_text or decision.summary,
            )
        if decision.outcome is Outcome.EXPLAIN:
            return PipelineResult(status="EXPLAIN", stage="policy", decision=decision)
        if decision.outcome is Outcome.PREPARED:
            return PipelineResult(status="PREPARED", stage="policy", decision=decision)
        if decision.outcome is Outcome.REJECT:
            return PipelineResult(
                status="REJECTED", stage="policy", decision=decision,
                detail=decision.detail,
            )

        # --- Stage 5: APPROVED -> human confirms the DETERMINISTIC summary. ---
        assert decision.outcome is Outcome.APPROVED and decision.token is not None
        exposure = describe_public_exposure(
            decision.token.action, offline=self._offline
        )
        confirmed = self._confirm(decision.summary, exposure)
        self._log(
            "confirmation",
            {"summary": decision.summary, "confirmed": bool(confirmed)},
        )
        if not confirmed:
            # Broker is never touched: the token is simply discarded.
            return PipelineResult(
                status="DECLINED", stage="confirm", decision=decision,
                exposure=exposure,
            )

        # --- Stage 6: redeem the token. Any policy/broker rejection here is a ---
        # clean REJECTED result (not a crash): the engine burns the nonce before
        # executing, so a rejected trade leaves no live token to retry.
        try:
            order = self._engine.approve_and_execute(decision.token)
        except (PolicyViolation, BrokerError) as exc:
            self._log("execute_rejected", {"error": str(exc)})
            return PipelineResult(
                status="REJECTED", stage="execute", decision=decision,
                exposure=exposure, detail=str(exc),
            )

        self._log("executed", {"order": order.as_dict()})
        return PipelineResult(
            status="EXECUTED", stage="execute", decision=decision,
            order=order, exposure=exposure,
        )


# --------------------------------------------------------------------------- #
# rich CLI dashboard
# --------------------------------------------------------------------------- #
def _demo_stub_proposal(user_request: str, external_context: Optional[str]) -> dict:
    """A tiny deterministic 'model' for ``--stub`` so the dashboard runs offline.

    Not a real NLU — it does crude keyword matching only, enough to drive the
    dashboard without Ollama. Everything it returns is still validated and
    policed exactly like live model output.
    """
    text = user_request.lower()
    action = "BUY"
    if "sell" in text:
        action = "SELL"
    elif "switch" in text:
        action = "SWITCH"
    elif "explain" in text or "what is" in text:
        return {"action": "EXPLAIN", "reason": "Explanation requested.",
                "needs_clarification": False}

    # Pick an allow-listed asset if one is mentioned; else ask for clarification.
    asset = None
    for candidate in ("RELIANCE.NS", "TCS.NS", "NIFTYBEES.NS",
                      "119091", "120716", "122639"):
        if candidate.lower() in text:
            asset = candidate
            break
    if asset is None:
        return {
            "action": "CLARIFY", "needs_clarification": True,
            "clarification_question": "Which allow-listed asset should I trade?",
            "reason": "Asset not specified.",
        }

    # Grab the first rupee-like amount; default to a small funded notional.
    amount = 10000.0
    for token in text.replace("\u20b9", " ").replace(",", "").split():
        try:
            amount = float(token)
            break
        except ValueError:
            continue

    out = {"action": action, "asset": asset, "amount": amount,
           "reason": f"Stub-proposed {action} from request.",
           "needs_clarification": False}
    if action == "SWITCH":
        out["source_asset"] = "119091"
    return out


def _render_portfolio(console: Any, broker: PaperBroker) -> None:
    from rich.panel import Panel
    from rich.table import Table

    pf = broker.get_portfolio()
    cash = Decimal(str(pf.get("cash", 0)))
    ds = pf.get("daily_spend") or {}
    spent = Decimal(str(ds.get("spent", 0)))

    table = Table(title="Portfolio (INR)", expand=True)
    table.add_column("Asset")
    table.add_column("Units", justify="right")
    table.add_column("Avg cost", justify="right")
    holdings = pf.get("holdings") or {}
    if not holdings:
        table.add_row("[dim]— no holdings —[/dim]", "", "")
    for asset, h in holdings.items():
        table.add_row(asset, f"{h.get('units')}", f"₹{h.get('avg_cost')}")

    remaining = DAILY_LIMIT - spent
    summary = (
        f"Cash: [bold]₹{cash}[/bold]    "
        f"Daily spend: ₹{spent} / ₹{DAILY_LIMIT}  "
        f"(remaining ₹{remaining})"
    )
    console.print(table)
    console.print(Panel(summary, title="Cash & Daily Cap"))


def _render_exposure(console: Any, exposure: dict) -> None:
    from rich.panel import Panel

    if not exposure:
        return
    lines = [f"Mode: {'OFFLINE' if exposure.get('offline') else 'LIVE'}"]
    egress = exposure.get("network_egress") or []
    if egress:
        for e in egress:
            lines.append(f"→ {e['destination']}: leaks {', '.join(e['leaks'])}")
    else:
        lines.append("→ No external network traffic.")
    lines.append("")
    lines.append("Stays local: " + "; ".join(exposure.get("stays_local", [])))
    if exposure.get("notes"):
        lines.append(f"\n[dim]{exposure['notes']}[/dim]")
    console.print(Panel("\n".join(lines), title="Privacy & Public Exposure"))


def _render_decision(console: Any, result: PipelineResult) -> None:
    from rich.panel import Panel

    style = {
        "EXECUTED": "green", "DECLINED": "yellow", "REJECTED": "red",
        "CLARIFY": "cyan", "EXPLAIN": "blue", "PREPARED": "magenta",
    }.get(result.status, "white")
    body = f"[bold]{result.status}[/bold] (stage: {result.stage})"
    if result.decision is not None:
        body += f"\n\n{result.decision.summary}"
    if result.detail:
        body += f"\n\n[dim]{result.detail}[/dim]"
    if result.clarification:
        body += f"\n\nQuestion: {result.clarification}"
    if result.order is not None:
        body += f"\n\nFilled: {result.order.as_dict()}"
    console.print(Panel(body, title="Policy Decision", border_style=style))


def _cli_confirm(console: Any) -> ConfirmFn:
    """Build a confirm_fn that shows the deterministic summary + exposure and
    accepts only an exact ``YES`` — a non-empty, explicit human gate."""
    from rich.panel import Panel

    def _confirm(summary: str, exposure: dict) -> bool:
        _render_exposure(console, exposure)
        console.print(Panel(summary, title="Confirm this EXACT trade",
                            border_style="bold yellow"))
        try:
            answer = input("Type YES to execute (anything else cancels): ")
        except EOFError:
            return False
        return answer.strip() == "YES"

    return _confirm


def _read_factsheet(path: str, console: Any) -> Optional[str]:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return fh.read()
    except OSError as exc:
        console.print(f"[red]Could not read fact sheet:[/red] {exc}")
        return None


def main(argv: Optional[list[str]] = None) -> int:
    """Interactive rich dashboard. Returns a process exit code."""
    parser = argparse.ArgumentParser(description="Guarded AI Investment Assistant")
    parser.add_argument("--offline", action="store_true",
                        help="Use broker fallback prices; zero external egress.")
    parser.add_argument("--tier", choices=[t.value for t in Tier],
                        default=Tier.EXECUTE.value, help="Authority ceiling.")
    parser.add_argument("--factsheet", default=None,
                        help="Path to an (untrusted) fund fact sheet to attach.")
    parser.add_argument("--stub", action="store_true",
                        help="Use a built-in offline proposer instead of Ollama.")
    parser.add_argument("--portfolio", default="data/portfolio.json",
                        help="Portfolio JSON path.")
    args = parser.parse_args(argv)

    # The policy engine's summaries and our panels use the ₹ (U+20B9) symbol, which
    # crashes Windows' default cp1252 console. Force UTF-8 (replacing on the rare
    # unencodable glyph) so the dashboard never dies on an encoding error.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass

    from rich.console import Console

    console = Console()
    broker = PaperBroker(portfolio_path=args.portfolio, offline=args.offline)
    engine = PolicyEngine(broker)
    privacy = PrivacyFilter()
    tier = Tier(args.tier)

    factsheet_text = (
        _read_factsheet(args.factsheet, console) if args.factsheet else None
    )
    stub_mode = args.stub

    console.rule("[bold]Guarded AI Investment Assistant[/bold]")
    console.print(
        "Commands: [cyan]:portfolio[/cyan] [cyan]:tier <EXPLAIN|PREPARE|EXECUTE>[/cyan] "
        "[cyan]:factsheet <path>[/cyan] [cyan]:stub[/cyan] [cyan]:quit[/cyan]\n"
        "Type a trade request in plain English, or a command above."
    )
    if stub_mode:
        console.print("[yellow]Stub proposer active (no Ollama).[/yellow]")
    _render_portfolio(console, broker)

    while True:
        try:
            line = input(f"\n[{tier.value}] > ").strip()
        except EOFError:
            break
        if not line:
            continue
        if line in (":quit", ":q", ":exit"):
            break
        if line == ":portfolio":
            _render_portfolio(console, broker)
            continue
        if line.startswith(":tier"):
            parts = line.split()
            try:
                tier = Tier(parts[1].upper())
                console.print(f"Tier -> [bold]{tier.value}[/bold]")
            except (IndexError, ValueError):
                console.print("[red]Usage: :tier EXPLAIN|PREPARE|EXECUTE[/red]")
            continue
        if line.startswith(":factsheet"):
            parts = line.split(maxsplit=1)
            if len(parts) == 2:
                factsheet_text = _read_factsheet(parts[1].strip(), console)
                if factsheet_text is not None:
                    console.print(f"[green]Attached fact sheet:[/green] {parts[1].strip()}")
            else:
                factsheet_text = None
                console.print("Detached fact sheet.")
            continue
        if line == ":stub":
            stub_mode = not stub_mode
            console.print(f"Stub proposer: [bold]{'ON' if stub_mode else 'OFF'}[/bold]")
            continue

        # A plain request -> run the full guarded pipeline.
        chat_fn = (
            make_stub_chat_fn(_demo_stub_proposal(line, factsheet_text))
            if stub_mode else None
        )
        pipeline = GuardedPipeline(
            broker=broker, engine=engine, privacy_filter=privacy,
            confirm_fn=_cli_confirm(console), chat_fn=chat_fn,
            log_path="data/audit.log", offline=args.offline,
        )
        try:
            result = pipeline.run(line, factsheet_text, tier=tier)
        except Exception as exc:  # noqa: BLE001 - CLI must never crash on one turn
            console.print(f"[red]Pipeline error:[/red] {exc}")
            continue
        _render_decision(console, result)
        if result.status == "EXECUTED":
            _render_portfolio(console, broker)

    console.print("Goodbye.")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
