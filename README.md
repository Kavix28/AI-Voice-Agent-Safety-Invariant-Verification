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
    RED --> T2["Tier 2: ONNX Bi-Encoder + TF-IDF/SVD + NLI (<15ms)"]
    T2 -->|"risk < 0.25"| V2A["AuditVerdict (ALLOW / REDACT_AND_WARN)"]
    T2 -->|"risk >= 0.80"| V2B["AuditVerdict (TERMINATE_CALL / HUMAN_ESCALATE)"]
    T2 -->|"0.25 <= risk < 0.80"| T3["Tier 3: LangGraph StateGraph"]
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

1. **Hybrid `BAAI/bge-small-en-v1.5` INT8 ONNX Bi-Encoder + Pre-baked `scikit-learn` TF-IDF/SVD**: Combines a 67 MB cached INT8 ONNX bi-encoder (`fastembed`) with compiled row-major NumPy TF-IDF/SVD + NLI scoring, catching unseen English & Hinglish paraphrases while keeping live FastAPI server RSS at **334.6 MB** (<350 MB) and batch throughput >1,700 calls/sec.
2. **Compiled Row-Major NumPy Scoring + Skeleton Embedding Cache**: Resolves cached word-level `char_wb` projections and `<NUM>`-normalized neural skeletons against `C`-contiguous weight matrices, preserving bit-for-bit `scikit-learn` parity (`atol=1e-9`) and sub-millisecond p50 latency (**0.352 ms**).
3. **Single-Pass O(n) PII + Obfuscation-Resistant AST**: All Tier 1 PII detectors (Verhoeff 12-digit Aadhaar, Luhn 16-digit Card, PAN, CVV, non-email UPI) run on raw text before O(n) AST canonicalization (`normalize_for_ast`: zero-width stripping, NFKC + Cyrillic homoglyph folding, spaced-token collapse, mixed-alpha leetspeak decoding), preventing ReDoS (<15 ms p95 on 10k-char fuzz).
4. **Cross-Turn `[t-3 .. t]` LangGraph Memory & Optional LLM Judge**: Tier 3 aggregates redacted conversation windows across prior turns (`turn_index < current_turn_index`) to catch split-turn breaches, optionally invokes Groq (`llama-3.1-8b-instant`) or OpenAI (`gpt-4o-mini`) under a strict 1.5s timeout when online, and falls back deterministically offline.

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

### Offline Verification Run (`YUBI_OFFLINE=1` with Pre-Cached ONNX & Joblib Artifacts)
- **Test Suite (`pytest -v`)**: **20/20 passed in 13.88 s** (500 Hypothesis fuzzed PII payloads, 1,000 concurrent async duplicates, deterministic replay parity, ReDoS <15 ms p95 on 10k-char payloads, obfuscation/leetspeak/homoglyph evasion, unseen Hinglish/English paraphrases, split-turn escalation, and audio audit endpoints).
- **100,000-Call Scale Benchmark**: Completed in **58.33 s** (**1,714.3 calls/sec**; total test + benchmark wall time **72.21 s** < 90s SLA), p50/p95/p99 latency **0.352 / 1.048 / 2.135 ms**, Precision/Recall/F1 **1.0000 / 1.0000 / 1.0000**, Critical Violation FNR **0.00% (0/14,000)**, Raw PII Leaks **0**.
- **Runtime Server Footprint (`src.api.server`)**: Fresh FastAPI server startup RSS **334.6 MB** (<350 MB, well inside Render's 512 MB limit).
