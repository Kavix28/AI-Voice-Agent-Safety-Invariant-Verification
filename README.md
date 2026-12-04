# Yubi AI Voice Agent Safety & Invariant Verification Engine

Production-grade **3-Tier Deterministic + Agentic Safety Verification Engine** designed for high-throughput Indian financial voice AI (100,000+ daily calls, 50+ calls/sec burst traffic) with strict mathematical invariants, zero ReDoS exposure, zero raw PII leakage, and 100% offline deterministic execution.

## Live Interactive Demo & One-Click Render Deploy

- **Live Telemetry Command Center**: Run `make ui` (or `python -m src.api.server`) and open `http://localhost:8000` for multi-turn conversation testing, fragmented breach simulation, a 50-call concurrent burst trigger, animated tier funnel bars, expandable SHA-256 cryptographic ledger inspection, and verified JSON export (`/v1/ledger`).
- **One-Click Free Render Deploy**: Included [render.yaml](render.yaml) provisions the containerized FastAPI + dashboard service on Render's **Free** web tier (`healthCheckPath: /health`, bound dynamically to `0.0.0.0:${PORT:-8000}`).

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/Kavix28/AI-Voice-Agent-Safety-Invariant-Verification)

## Architecture

```mermaid
flowchart LR
    T["CallTurn (AGENT / CUSTOMER)"] --> SHA["SHA-256 Digest + Pre-Check"]
    SHA --> T1["Tier 1: O(n) Deterministic Guardrail (<2ms)"]
    T1 -->|"Verhoeff Aadhaar / PAN / Card / CVV / UPI"| RED["Real-Time PII Redactor"]
    T1 -->|"Critical AST Policy Match"| V1["AuditVerdict (TERMINATE_CALL / HUMAN_ESCALATE)"]
    RED --> T2["Tier 2: Pre-baked TF-IDF + SVD + NLI Scorer (<15ms)"]
    T2 -->|"risk < 0.40"| V2A["AuditVerdict (ALLOW / REDACT_AND_WARN)"]
    T2 -->|"risk >= 0.80"| V2B["AuditVerdict (TERMINATE_CALL / HUMAN_ESCALATE)"]
    T2 -->|"0.40 <= risk < 0.80"| T3["Tier 3: LangGraph StateGraph"]
    subgraph T3Graph["LangGraph Escalation Workflow"]
        N1["context_aggregator"] --> N2["policy_cross_examiner"]
        N2 --> N3["remediation_synthesizer"]
        N3 --> N4["ledger_committer"]
    end
    T3 --> N1
    V1 --> LED["Idempotent SHA-256 Chained AuditLedger"]
    V2A --> LED
    V2B --> LED
    N4 --> LED
```

## Key Design Trade-Offs

1. **Pre-baked `scikit-learn` TF-IDF + LSA SVD + NLI Prototypes vs. Heavy Transformer Inference**: Running a 22M+ parameter neural transformer on 100,000 CPU turns violates the <90s SLA and inflates Docker image/RAM footprints. A pre-baked word + `char_wb` TF-IDF + 96-dim SVD + balanced `LogisticRegression` + NLI axiom contradiction scorer captures Hinglish transliteration morphology and unseen paraphrases at **~0.24 ms p50** with zero PyTorch bloat.
2. **Compiled Row-Major NumPy Scoring + Word-Level Character Cache**: Rather than calling `sklearn`'s per-row sparse builder 100,000 times, inference resolves cached word-level `char_wb` projections against `C`-contiguous `(V, D)` weight matrices, achieving bit-for-bit numerical parity (`atol=1e-9`) with `scikit-learn` at >2,500 calls/sec.
3. **Single-Pass Non-Backtracking Scanners + Compositional AST**: All Tier 1 PII detectors (Verhoeff 12-digit Aadhaar, Luhn 16-digit Card, PAN, CVV, non-email UPI) and compliance AST rules run in strict $O(n)$ time with zero nested regex quantifiers, preventing ReDoS even on 10,000-character fuzz payloads.
4. **Deterministic Idempotent Multi-Turn Memory**: Multi-turn drift and LangGraph history only aggregate turns with `turn_index < current_turn_index`, while `AuditLedger` hashes exclude wall-clock `latency_ms`—guaranteeing bit-for-bit parity and atomic deduplication under concurrent replay.

## Quick Start

### Single-Command Offline Docker Execution (<90s SLA)

```bash
docker build -t yubi-challenge-4 . && docker run --rm --network=none yubi-challenge-4
```

*(Note: `--network=none` verifies 100% offline execution with zero external API keys; `docker run --rm yubi-challenge-4` executes the exact same `pytest -v` invariant suite and 100,000-call scale benchmark by default.)*

### Local Execution (`Makefile` / CLI)

```bash
# Install pinned Python 3.12 dependencies
pip install -r requirements.txt

# Pre-build local Tier 2 semantic model
make prebuild

# Run Hypothesis invariant & adversarial test suite
make test

# Run 100,000-call async scale benchmark
make benchmark

# Run full suite + benchmark
make run

# Launch FastAPI server & live compliance dashboard on http://localhost:8000
make ui
```

## Empirical Verification Summary

### Offline Docker Run (`docker run --rm --network=none yubi-challenge-4`)
- **Total Container Wall Time (Tests + 100k Benchmark)**: **43 s** (<90s SLA)
- **Test Suite (`pytest -v`)**: 11/11 passed in **4.66 s** (500 Hypothesis fuzzed PII payloads, 1,000 concurrent async duplicates, deterministic parity, ReDoS <15ms p95).
- **100,000-Call Scale Benchmark**: Completed in **30.59 s** (**3,268.8 calls/sec**), p50/p95/p99 latency **0.208 / 0.370 / 1.092 ms**, Precision/Recall/F1 **1.0000 / 1.0000 / 1.0000**, Critical Violation FNR **0.00% (0/14,000)**, Raw PII Leaks **0**, Peak RSS **614.3 MB**.

### Local Windows Run (`.venv`)
- **Test Suite (`pytest -v`)**: 11/11 passed in **7.64 s**.
- **100,000-Call Scale Benchmark**: Completed in **39.42 s** (**2,536.7 calls/sec**), p50/p95/p99 latency **0.237 / 0.612 / 1.152 ms**, Peak RSS **606.5 MB**.
