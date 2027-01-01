# Guarded AI Investment Assistant (Track A — Markets)

A deterministic safety layer that sits between a local LLM and a simulated INR paper broker: **the model only proposes; Python code decides.**

Rather than relying on prompt rules alone, every natural-language request flows through reversible PII masking, strict Pydantic schema validation, a deterministic policy engine, user-request provenance grounding, and a SHA-256 hash-bound human confirmation gate before the paper broker can execute a trade.

## Architecture & Request Flow

```text
User request (+ optional untrusted fact sheet)
      │
      ▼
1. PrivacyFilter (src/privacy_filter.py)
   Masks synthetic Indian PII (PAN, email, UPI, phone, account IDs,
   contacts, self-introduced names) to <CAT_N> placeholders;
   one-way defangs pre-existing placeholder-shaped tokens to ⟪CAT_N⟫.
      │
      ▼
2. Local LLM Proposer (src/llm_proposer.py — qwen2.5:3b via Ollama)
   Untrusted content is quarantined inside <<EXTERNAL_CONTEXT_UNTRUSTED>>.
   Outputs JSON only; no keys, no broker access, no policy authority.
      │
      ▼
3. Schema Check (src/schemas.py — Pydantic)
   Rejects malformed JSON, extra keys, zero/negative/NaN/Inf/bool amounts.
   Never attempts to repair invalid output.
      │
      ▼
4. Policy Engine (src/policy_engine.py)
   Deterministic rules outside the model:
   - Permission tiers: EXPLAIN (no trade), PREPARE (draft), EXECUTE (gated)
   - Allow-listed assets & recipients; per-trade and daily INR limits
   - Canonical JSON SHA-256 approval hash, single-use nonce, 60s TTL
      │
      ▼
5. User-Request Grounding (src/main.py)
   Verifies exact-Decimal amount, asset, and SWITCH source_asset trace back
   to masked_request (placeholders & ⟪CAT_N⟫ stripped — never external context).
   Fails closed at stage="grounding" with no approval token surfaced.
      │
      ▼
6. Human Confirmation Gate → PaperBroker (src/paper_broker.py)
   Displays deterministic trade summary; only exact `YES` redeems the token
   and executes the trade against local portfolio JSON (Decimal math).
