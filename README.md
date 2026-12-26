# arch-council

A lightweight, zero-dependency Python CLI for **peer-to-peer multi-agent architecture debates**. There is no supervisor or "boss" LLM — three equal engineers debate for two rounds, cross-examine each other's arguments, vote, and pure Python tallies the ballots.

## How It Works

```text
                       [ Architecture Question + --context ]
                                         |
            +----------------------------+----------------------------+
            v                            v                            v
  +--------------------+       +--------------------+       +--------------------+
  |   Performance      |       |  Cost & Simplicity |       | Scale & Reliability|
  |     Engineer       |       |      Advocate      |       |      Engineer      |
  +--------------------+       +--------------------+       +--------------------+
            |                            |                            |
            +---- Round 1: independent JSON positions & own risks ----+
                                         |
                         (All 3 Round 1 entries shared
                          symmetrically with every peer)
                                         |
            +----------------------------+----------------------------+
            v                            v                            v
  +--------------------+       +--------------------+       +--------------------+
  | Read both peers,   |       | Read both peers,   |       | Read both peers,   |
  | name disagreement, |       | name disagreement, |       | name disagreement, |
  | cast final vote    |       | cast final vote    |       | cast final vote    |
  +--------------------+       +--------------------+       +--------------------+
            |                            |                            |
            +---- Round 2: cross-examination (hard cap: 2 rounds) ----+
                                         |
                                         v
                    +------------------------------------------+
                    |   Pure Python Vote Tally (no LLM boss)   |
                    |  Winner + count  OR  1-1-1 tie flagged   |
                    +------------------------------------------+
```

## The Three Equal Peers

| Tag | Peer | Lens |
|---|---|---|
| `PERF` | Performance Engineer | Latency, throughput, memory/CPU overhead, bottlenecks |
| `COST` | Cost & Simplicity Advocate | Developer time, operational burden, infra cost, avoiding over-engineering |
| `SCALE` | Scale & Reliability Engineer | Future growth, fault tolerance, migrations, failure modes |

## Requirements

- Python 3.9+ (uses **only the standard library** — no `pip install` required)
- An OpenAI-compatible LLM endpoint (defaults to local Ollama)

## Configuration (Environment Variables)

| Variable | Fallback | Default | Purpose |
|---|---|---|---|
| `LLM_BASE_URL` | `OPENAI_BASE_URL`, `OLLAMA_HOST` | `http://localhost:11434/v1` | OpenAI-compatible base URL |
| `LLM_MODEL` | `OPENAI_MODEL` | `qwen2.5:3b` | Model name |
| `LLM_API_KEY` | `OPENAI_API_KEY`, `HF_TOKEN` | _(empty)_ | Bearer token (optional for Ollama) |
| `LLM_TIMEOUT` | — | `120` | Request timeout in seconds |

### Local Ollama (default)

```powershell
ollama pull qwen2.5:3b
python cli.py "SQLite vs Postgres for an MVP with 1k daily users"
```

Using Qwen3 (thinking tags `<think>...</think>` are stripped automatically before JSON parsing):

```powershell
$env:LLM_MODEL = "qwen3:4b"
python cli.py "SQLite vs Postgres for an MVP with 1k daily users"
```

### HuggingFace Router / Inference Endpoint

```powershell
$env:LLM_BASE_URL = "https://router.huggingface.co/v1"
$env:LLM_MODEL = "Qwen/Qwen2.5-7B-Instruct"
$env:HF_TOKEN = "hf_your_token_here"
python cli.py "SQLite vs Postgres for an MVP with 1k daily users"
```

### Any OpenAI-Compatible Endpoint

```powershell
$env:LLM_BASE_URL = "https://api.openai.com/v1"
$env:LLM_MODEL = "gpt-4o-mini"
$env:OPENAI_API_KEY = "sk-your-key-here"
python cli.py "SQLite vs Postgres for an MVP with 1k daily users"
```

## Sample Architecture Prompts

### 1. Database Choice for an Early-Stage SaaS

```powershell
python cli.py "SQLite vs Postgres for an MVP with 1k daily users" --context "Team of 2 devs, single VPS deployment today, read-heavy workload, multi-region unlikely for 18 months."
```

### 2. Service Architecture Under Tight Deadline

```powershell
python cli.py "Modular monolith vs microservices for a new B2B payments backend" --context "4 backend engineers, SOC2 audit in 9 months, bursty webhook traffic, need clear isolation between billing and ledger writes."
```

You can also pass a file path to `--context` (e.g., `--context constraints.txt`) or add `--json` to emit machine-readable JSON on stdout while progress logs go to stderr.

## File Layout

- `cli.py` — Argument parsing, `--context` file/text loading, and terminal summary formatting
- `council.py` — Hard-capped 2-round debate loop and deterministic Python vote tally
- `personas.py` — System prompts and Round 1 / Round 2 prompt builders for the three peers
- `llm.py` — Standard-library OpenAI-compatible client with `<think>` stripping, JSON extraction fallback, and one repair retry
