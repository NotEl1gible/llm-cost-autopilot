# LLM Cost Autopilot

**A routing layer that puts each request on the cheapest model that can handle
it — and proves the cheap route held quality.** An OpenAI-compatible gateway
that classifies request complexity, routes to the cheapest capable model,
serves a semantic cache, and validates its own routing decisions.

> Every team running LLMs at scale over-provisions model calls and bleeds money.
> This project treats AI as a **business problem**: spend the least you can while
> keeping quality above a floor — and measure both sides of that trade-off.

[![ci](https://github.com/NotEl1gible/llm-cost-autopilot/actions/workflows/ci.yml/badge.svg)](https://github.com/NotEl1gible/llm-cost-autopilot/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11%2B-blue)
![license](https://img.shields.io/badge/license-MIT-lightgrey)

---

## What it does

```mermaid
flowchart LR
    R[request] --> N["normalize + scope"]
    N --> C{"semantic<br/>cache?"}
    C -- hit --> H[["return cached · $0"]]
    C -- miss --> K["compress<br/>(optional)"]
    K --> CL["classify<br/>complexity"]
    CL --> RT["route:<br/>cheapest capable"]
    RT --> P["provider<br/>(+ failover)"]
    P --> L["log + cost/latency"]
    L -. "sample ~8%" .-> V["validate<br/>(labels / LLM-judge)"]
    V -. "tunes thresholds" .-> CL
```

The **hot path** (`normalize → cache → compress → classify → route → call → log`)
is synchronous. The **cold path** (sampled validation) runs on a fraction of
traffic and tunes the thresholds.

## The business framing: two ways to be wrong

The whole game is estimating *"will the cheap model be good enough for **this**
request?"* — and there are two error types the system must balance:

| Error | What happened | Cost |
|---|---|---|
| **under-provision** | routed too cheap → quality too low | bad output |
| **over-provision** | routed too expensive → a cheaper model would've sufficed | wasted money |

Goal: **minimize cost subject to quality ≥ a floor.** The validation loop measures
both rates (the *routing regret*) and adjusts.

---

## Measured demo (offline, mock provider — reproducible with no API key)

```mermaid
xychart-beta
    title "Cost saved vs all-Opus baseline (18 mixed requests)"
    x-axis ["all-Opus", "Autopilot routing", "+ semantic cache"]
    y-axis "cost saved %" 0 --> 100
    bar [0, 40, 100]
```

**Routing** — a mix of trivial / moderate / hard requests, routed across three
Claude tiers (`haiku` / `sonnet` / `opus` as cheap / mid / expensive):

```text
$ python autopilot.py demo --provider mock
--- totals ---
requests:         18
routed cost:      $0.005850
all-Opus cost:    $0.009710   (baseline)
saved:            $0.003860  (40%)
tier match:       15/18   under-provision 3   over-provision 0
tier distribution: cheap 8, mid 5, expensive 5
```

**Semantic cache** — run the batch again; identical requests are served for free:

```text
$ python autopilot.py demo --provider mock --cache --twice
--- totals ---
routed cost:      $0.000000
saved:            $0.009710  (100%)
cache:            18 hits / 18  (100%),  $0.005850 saved by cache
```

`tier match 15/18` and `under-provision 3` are **honest** — the heuristic
classifier v0 misroutes a few borderline cases. That gap is exactly what the
validation loop exists to catch and tune (not something to overfit away).

### With real models

A proof-style request routes to a mid-tier model — a real answer, still ~40%
cheaper than sending it to Opus:

```text
$ python autopilot.py route --provider anthropic "Prove that sqrt(2) is irrational, step by step."
tier=mid (score 0.569) -> claude-sonnet-4-6  cost $0.007758 (opus $0.012930)
# Proof that √2 is Irrational
## Setup
We use proof by contradiction. Assume, contrary to what we want to prove, that √2 is rational...
```

---

## Quickstart

```bash
pip install -r requirements.txt

# offline, no key — routing + savings report
python autopilot.py demo  --provider mock
python autopilot.py demo  --provider mock --cache --twice   # show cache hits
python autopilot.py route --provider mock "Prove sqrt(2) is irrational"

# real models (put your key in a gitignored .env: ANTHROPIC_API_KEY=sk-ant-...)
python autopilot.py demo --provider anthropic

# the gateway (OpenAI-compatible; provider=mock by default)
uvicorn app:app --reload
curl -s localhost:8000/v1/chat/completions -d '{"messages":[{"role":"user","content":"What is the capital of France?"}]}'
# -> response + X-Autopilot-Model / X-Autopilot-Cost-USD / X-Autopilot-Saved-USD headers

pytest -q      # 11 offline tests
```

---

## How it works

**normalize + scope.** Clean the user text (whitespace, unicode NFC; lowercase
only for the embedding/classifier, never the payload). `scope` is a hash of the
*conditions that must match exactly* — `sha256({system, tools, response_format,
context, config_version})`. The question text is **not** in the scope (the
embedding handles that). The cache only compares within one scope, so it can
never serve a support-bot answer to a pirate-bot request.

**semantic cache.** Embed the question, cosine-search the nearest prior entry
*within the same scope*; a hit above the similarity threshold returns the stored
answer for **$0**. Uses a local, zero-dependency lexical embedder by default
(deterministic, offline) — swappable for a real `fastembed` MiniLM for true
paraphrase matching. TTL + LRU eviction; `no_cache` flag skips it.

**compress.** Heuristic token reduction (collapse whitespace, truncate old
conversation turns) behind a flag. LLMLingua-style learned compression is a
documented next step.

**classify → route.** A heuristic complexity score (length, code, reasoning
keywords, task type) picks a tier; the router selects the **cheapest model whose
tier ≥ required**, with failover to a sibling model on provider error.

**validate.** Offline it compares the routed tier to labels (`under` / `over`
provision — implemented & tested). Online, on real unlabeled traffic, a sampled
**LLM-as-judge** rates whether the routed answer clears the quality floor and
whether a cheaper model would also pass (`autopilot.py validate --provider
anthropic`). The regret-counting logic is unit-tested with an injected judge.

---

## The gateway

`app.py` is a thin FastAPI shell exposing `POST /v1/chat/completions`
(OpenAI-shaped). The caller's `model` field is **ignored** — the autopilot picks
it. The response carries an `x_autopilot` block and `X-Autopilot-*` headers with
the chosen model, cost, and savings, so cost is observable per request.

---

## Design decisions (and what's intentionally *not* here)

- **One provider, three tiers for the MVP.** Routing across Claude
  `haiku`/`sonnet`/`opus` is real cost routing on a single key. OpenAI and Ollama
  plug into the same `complete()` seam later.
- **Local embeddings for the cache.** Anthropic has no first-party embeddings
  API (it partners with Voyage), so the cache uses a local model — free, offline,
  and on-theme with the project's local-model angle.
- **Golden/demo requests are JSONL in git**, not a database — reviewable and diffable.
- **No Product Quantization (PQ).** PQ compresses *embedding vectors* for
  billion-scale ANN search; our cache holds thousands of vectors where numpy
  brute-force cosine is microseconds. Included only as a *scale-out note*, not code.
- **Single file first (Karpathy-style).** `autopilot.py` holds the whole pipeline;
  it splits into modules only when it hurts.

---

## Repo layout

```
autopilot.py      # the whole pipeline: providers, cache, compress, classify, router, validator, CLI
app.py            # thin OpenAI-compatible FastAPI gateway
config.yaml       # model registry (tiers + prices) + thresholds
requests.jsonl    # 18 labeled demo requests (trivial / moderate / hard)
test_autopilot.py # 11 offline unit tests
requirements.txt
```

## Roadmap
- Online LLM-judge validation wired to auto-tune thresholds; add false-hit and
  compression-regret axes.
- Real semantic embeddings (`fastembed` MiniLM) as the cache default.
- OpenAI + Ollama providers; LLMLingua prompt compression; a Streamlit dashboard.
- Scale-out: FAISS IVF-PQ for the vector index past ~1M cache entries.

## License
MIT.
