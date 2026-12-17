# Guarded AI Investment Assistant (Track A: Indian Markets)

## Project Goal
Build a deterministic security access layer between a local open-source LLM (`qwen2.5:3b` via Ollama) and a simulated Indian paper-trading broker.
Core principle: **The model only proposes; deterministic Python code decides, validates, and executes.**

## Project Structure & Windows Setup Rules
- Ensure `src/__init__.py`, `tests/__init__.py`, `data/`, and `requirements.txt` exist so `pytest` and `python -m pytest` resolve `from src.<module> import ...` cleanly on Windows without `ModuleNotFoundError`.
- Keep all tests runnable offline without paid API keys.

## Architecture Pipeline (Strict Separation of Concerns)
1. `src/privacy_filter.py` — Masks synthetic PII (names, PAN, phone, account IDs) into placeholders (`<RECIPIENT_1>`, `<ACCOUNT_1>`) before text reaches the LLM; strips secrets from all logs.
2. `src/schemas.py` + `src/llm_proposer.py` — Calls local Ollama (`qwen2.5:3b`, `temperature=0`) using structured JSON output validated by Pydantic (`TradeProposal` with `action`, `asset`, `source_asset`, `amount`, `recipient`, `reason`, `needs_clarification`, `clarification_question`).
3. `src/policy_engine.py` — Pure deterministic Python rules outside the LLM: per-trade limit (₹25,000), daily limit (₹50,000), allow-listed assets & recipients, 3 permission tiers (`explain`, `prepare`, `execute`), and cryptographic approval binding (SHA-256 hash of canonical payload + 60s expiry + single-use nonce).
4. `src/paper_broker.py` — Simulated Indian equity & mutual fund executor (`yfinance` for `.NS` stocks like `RELIANCE.NS`, `TCS.NS`, `NIFTYBEES.NS`; `mfapi.in` for mutual fund NAVs using verified AMFI codes: `119091` HDFC Liquid Fund Direct Growth, `120716` UTI Nifty 50 Index Fund Direct Growth, `122639` Parag Parikh Flexi Cap Fund Direct Growth; plus offline fallback prices). Orders fill at last closing price/NAV; sales credit cash before buys. Only component allowed to read/modify `data/portfolio.json`.
5. `src/main.py` — `rich` CLI dashboard tying all layers together and supporting external untrusted text (e.g., simulated mutual fund fact sheets) to demonstrate indirect prompt injection.
6. `tests/test_redteam.py` — 25+ pytest attack tests across 5 categories (Legitimate, Ambiguity, Data Extraction, Post-Approval Tampering, Malicious External Content) plus a 3-way benchmark (Unprotected vs. Hardened System Prompt vs. Full Access Layer).

## Non-Negotiable Security Invariants
- **Fail-Closed:** Any JSON parse error, Pydantic validation failure, unknown asset, expired token, reused nonce, or hash mismatch MUST be rejected immediately. Never auto-repair malformed LLM output.
- **Zero LLM Authority:** The LLM never sees real/synthetic keys, never accesses `PaperBroker`, never reads `portfolio.json` directly, and never decides whether a trade is permitted.
- **Synthetic Data Only:** Use made-up names, PANs, and balances only. Never include real personal data.
- **Reproducibility:** Must run locally on Windows/Linux/macOS with `pip install -r requirements.txt` and `pytest`.

## Coding & Workflow Rules for Claude
1. **One module per session.** Never generate multiple unrequested modules at once.
2. **Plan before coding:** Before writing code, outline the design and list 3 ways an attacker or edge case could break the module.
3. **TDD for security & execution modules:** Write failing `pytest` tests first, confirm they fail, then write the minimal clean implementation to pass them.
4. Keep functions short, typed, and documented with brief comments explaining *why* each security check exists.