#!/usr/bin/env python3
"""
LLM Cost Autopilot — a routing layer that sends each request to the cheapest
model that can handle it, with a semantic cache, optional prompt compression,
and a validation loop that checks the cheap route held quality.

Hot path:  normalize -> [cache] -> [compress] -> classify -> route -> provider -> log
Cold path: sampled validation -> tune thresholds  (regret: under/over/false-hit/...)

Single file on purpose (Karpathy-style): working end-to-end first, grow later.

Usage:
    python autopilot.py demo  --provider mock                 # offline, no key
    python autopilot.py demo  --provider mock --cache --twice # show cache hits
    python autopilot.py route --provider mock "Prove sqrt(2) is irrational"
    ANTHROPIC_API_KEY=... python autopilot.py demo --provider anthropic
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np


def load_dotenv(path: str = ".env") -> None:
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


# ----------------------------------------------------------------------------
# Config + registry
# ----------------------------------------------------------------------------
def load_config(path: str = "config.yaml") -> dict:
    import yaml
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def registry_of(cfg: dict) -> dict:
    return {m["name"]: m for m in cfg["models"]}


def tier_index(cfg: dict, tier: str) -> int:
    return cfg["tiers"].index(tier)


# ----------------------------------------------------------------------------
# Normalize + scope
# ----------------------------------------------------------------------------
def normalize(messages: list[dict]) -> dict:
    user_text = " ".join(m["content"] for m in messages if m["role"] == "user")
    system_text = " ".join(m["content"] for m in messages if m["role"] == "system")
    norm = re.sub(r"\s+", " ", unicodedata.normalize("NFC", user_text)).strip()
    return {"user_text": norm, "system_text": system_text, "embed_text": norm.lower()}


def scope_of(norm: dict, cfg: dict, params: dict | None = None) -> str:
    """The 'must match exactly' conditions (NOT the question text)."""
    payload = {"system": norm["system_text"], "config_version": cfg.get("config_version"),
               "params": params or {}}
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


# ----------------------------------------------------------------------------
# Classifier (heuristic v0 — the validation loop tunes it later)
# ----------------------------------------------------------------------------
HARD_KW = ["prove", "derive", "design", "architect", "optimize", "refactor", "debug",
           "analyze", "trade-off", "tradeoff", "step by step", "complexity", "distributed",
           "algorithm", "microservice", "asymptotic", "recommendation", "root cause"]
MID_KW = ["explain", "summarize", "write", "compare", "describe", "email", "product description"]
EASY_KW = ["capital", "translate", "yes or no", "convert", "define", "what is", "how much"]


def classify(text: str, cfg: dict) -> dict:
    t = text.lower()
    n_words = len(t.split())
    has_code = ("```" in text) or any(k in t for k in
                                      ["def ", "class ", "function", "import ", " sql", "regex", "return "])
    hard = sum(k in t for k in HARD_KW)
    mid = sum(k in t for k in MID_KW)
    easy = sum(k in t for k in EASY_KW)

    score = 0.12
    score += min(n_words / 110.0, 0.42)
    score += 0.22 if has_code else 0.0
    score += min(hard * 0.17, 0.50)
    score += min(mid * 0.11, 0.18)
    score -= 0.16 if easy else 0.0
    score = max(0.0, min(1.0, score))

    r = cfg["router"]
    tier = "cheap" if score <= r["cheap_max"] else ("mid" if score <= r["mid_max"] else "expensive")
    return {"score": round(score, 3), "tier": tier,
            "features": {"words": n_words, "code": has_code, "hard": hard, "mid": mid, "easy": easy}}


# ----------------------------------------------------------------------------
# Router
# ----------------------------------------------------------------------------
def route(needed_tier: str, cfg: dict) -> dict:
    need = tier_index(cfg, needed_tier)
    candidates = [m for m in cfg["models"] if tier_index(cfg, m["tier"]) >= need]
    return min(candidates, key=lambda m: m["price_in"] + m["price_out"])


def top_model(cfg: dict) -> dict:
    return max(cfg["models"], key=lambda m: tier_index(cfg, m["tier"]))


def cost(model_spec: dict, tin: int, tout: int) -> float:
    return tin / 1e6 * model_spec["price_in"] + tout / 1e6 * model_spec["price_out"]


# ----------------------------------------------------------------------------
# Providers
# ----------------------------------------------------------------------------
def generate(messages: list[dict], model: str, provider: str) -> dict:
    if provider == "mock":
        text_in = " ".join(m["content"] for m in messages)
        out = f"[mock:{model}] " + messages[-1]["content"][:60]
        return {"output": out, "tokens_in": max(1, len(text_in) // 4),
                "tokens_out": max(1, len(out) // 4), "error": None}
    try:
        out, tin, tout = _call_claude(messages, model)
        return {"output": out, "tokens_in": tin, "tokens_out": tout, "error": None}
    except Exception as e:
        return {"output": "", "tokens_in": 0, "tokens_out": 0, "error": f"{type(e).__name__}: {e}"}


def _call_claude(messages: list[dict], model: str):
    import anthropic
    system = " ".join(m["content"] for m in messages if m["role"] == "system")
    conv = [m for m in messages if m["role"] in ("user", "assistant")]
    kwargs = {"model": model, "max_tokens": 512, "messages": conv}
    if system:
        kwargs["system"] = system
    resp = anthropic.Anthropic().messages.create(**kwargs)
    text = "".join(b.text for b in resp.content if b.type == "text")
    return text, resp.usage.input_tokens, resp.usage.output_tokens


# ----------------------------------------------------------------------------
# Embeddings + semantic cache
# ----------------------------------------------------------------------------
EMBED_DIM = 256
_FE = None


def embed(text: str, kind: str = "mock") -> np.ndarray:
    if kind == "local":
        return _local_embed(text)
    # mock: hashed token bag -> deterministic, token-overlap cosine, zero-dep
    vec = np.zeros(EMBED_DIM, dtype=np.float32)
    for tok in re.findall(r"[a-z0-9]+", text.lower()):
        vec[int(hashlib.md5(tok.encode()).hexdigest(), 16) % EMBED_DIM] += 1.0
    n = np.linalg.norm(vec)
    return vec / n if n else vec


def _local_embed(text: str) -> np.ndarray:
    global _FE
    if _FE is None:
        from fastembed import TextEmbedding
        _FE = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
    return np.asarray(next(_FE.embed([text])), dtype=np.float32)


class SemanticCache:
    def __init__(self, cfg: dict):
        c = cfg["cache"]
        self.threshold = c["similarity_threshold"]
        self.ttl = c["ttl_seconds"]
        self.max_size = c["max_size"]
        self.kind = c.get("embedder", "mock")
        self.entries: list[dict] = []

    def lookup(self, embed_text: str, scope: str, now: float):
        cands = [e for e in self.entries if e["scope"] == scope and now - e["created_at"] <= self.ttl]
        if not cands:
            return None
        q = embed(embed_text, self.kind)
        sim, e = max(((float(np.dot(q, e["vec"])), e) for e in cands), key=lambda x: x[0])
        if sim >= self.threshold:
            e["last_used"] = now
            return {"entry": e, "similarity": sim}
        return None

    def store(self, embed_text, scope, answer, model, tin, tout, now):
        self.entries.append({"scope": scope, "vec": embed(embed_text, self.kind), "query": embed_text,
                             "answer": answer, "model": model, "tin": tin, "tout": tout,
                             "created_at": now, "last_used": now})
        if len(self.entries) > self.max_size:
            self.entries.sort(key=lambda e: e["last_used"])   # LRU
            self.entries = self.entries[-self.max_size:]


# ----------------------------------------------------------------------------
# Prompt compression (heuristic v0)
# ----------------------------------------------------------------------------
def compress(messages: list[dict], keep_turns: int = 6):
    cleaned = [{**m, "content": re.sub(r"\s+", " ", m["content"]).strip()} for m in messages]
    sys_msgs = [m for m in cleaned if m["role"] == "system"]
    conv = [m for m in cleaned if m["role"] != "system"]
    new = sys_msgs + conv[-keep_turns:]
    before = sum(len(m["content"]) for m in messages)
    after = sum(len(m["content"]) for m in new)
    return new, before - after


# ----------------------------------------------------------------------------
# Logging
# ----------------------------------------------------------------------------
def log_record(db_path: str, rec: dict) -> None:
    con = sqlite3.connect(db_path)
    con.execute("""CREATE TABLE IF NOT EXISTS requests (
        ts REAL, request_id TEXT, expected TEXT, tier TEXT, model TEXT, from_cache INT,
        cost_usd REAL, baseline_usd REAL, cost_saved REAL, tokens_in INT, tokens_out INT,
        latency_ms REAL, error TEXT)""")
    cols = ["ts", "request_id", "expected", "tier", "model", "from_cache", "cost_usd",
            "baseline_usd", "cost_saved", "tokens_in", "tokens_out", "latency_ms", "error"]
    con.execute(f"INSERT INTO requests VALUES ({','.join('?' * len(cols))})",
                [rec.get(c) for c in cols])
    con.commit()
    con.close()


# ----------------------------------------------------------------------------
# Pipeline: one request end to end
# ----------------------------------------------------------------------------
def route_request(req, cfg, provider, cache: SemanticCache | None = None,
                  use_compress=False, db_path=None) -> dict:
    norm = normalize(req["messages"])
    scope = scope_of(norm, cfg)
    reg = registry_of(cfg)
    top = top_model(cfg)
    now = time.time()

    rec = {"ts": now, "request_id": req.get("id", "?"), "expected": req.get("expected_tier"),
           "from_cache": 0, "cost_saved": 0.0, "similarity": None, "error": None}

    # --- cache gate ---
    if cache is not None and not req.get("no_cache"):
        hit = cache.lookup(norm["embed_text"], scope, now)
        if hit:
            e = hit["entry"]
            saved = cost(reg[e["model"]], e["tin"], e["tout"]) if e["model"] in reg else 0.0
            rec.update({"tier": "cache", "model": e["model"], "from_cache": 1,
                        "cost_usd": 0.0, "baseline_usd": round(cost(top, e["tin"], e["tout"]), 8),
                        "cost_saved": round(saved, 8), "similarity": round(hit["similarity"], 3),
                        "tokens_in": e["tin"], "tokens_out": e["tout"], "latency_ms": 0.0,
                        "output": e["answer"]})
            if db_path:
                log_record(db_path, rec)
            return rec

    # --- compress (optional) ---
    messages = req["messages"]
    if use_compress:
        messages, _ = compress(messages)

    # --- classify -> route -> call ---
    cls = classify(norm["embed_text"], cfg)
    model = route(cls["tier"], cfg)
    t0 = time.perf_counter()
    gen = generate(messages, model["name"], provider)
    latency = (time.perf_counter() - t0) * 1000
    c = 0.0 if gen["error"] else cost(model, gen["tokens_in"], gen["tokens_out"])
    base = 0.0 if gen["error"] else cost(top, gen["tokens_in"], gen["tokens_out"])

    rec.update({"score": cls["score"], "tier": cls["tier"], "model": model["name"],
                "cost_usd": round(c, 8), "baseline_usd": round(base, 8),
                "tokens_in": gen["tokens_in"], "tokens_out": gen["tokens_out"],
                "latency_ms": round(latency, 1), "error": gen["error"], "output": gen["output"]})

    if cache is not None and not gen["error"] and not req.get("no_cache"):
        cache.store(norm["embed_text"], scope, gen["output"], model["name"],
                    gen["tokens_in"], gen["tokens_out"], now)
    if db_path:
        log_record(db_path, rec)
    return rec


# labeled offline validation: compare routed tier vs the expected tier
def provision(cfg: dict, routed_tier: str, expected: str | None) -> str:
    if not expected or routed_tier == "cache":
        return "n/a"
    r, e = tier_index(cfg, routed_tier), tier_index(cfg, expected)
    return "under" if r < e else ("over" if r > e else "ok")


# ----------------------------------------------------------------------------
# Online validation loop: sampled LLM-as-judge (unlabeled traffic)
# ----------------------------------------------------------------------------
_JUDGE_SCHEMA = {"type": "object", "additionalProperties": False,
                 "required": ["reasoning", "score"],
                 "properties": {"reasoning": {"type": "string"},
                                "score": {"type": "integer", "enum": [1, 2, 3, 4, 5]}}}


def _judge(question: str, answer: str, model: str) -> float:
    """LLM-as-judge: is the answer good enough for the request? -> 0..1."""
    import anthropic
    msg = (f"Rate 1-5 whether the answer adequately handles the request.\n"
           f"Request: {question}\nAnswer: {answer}\nGive reasoning then a 1-5 score.")
    resp = anthropic.Anthropic().messages.create(
        model=model, max_tokens=200, messages=[{"role": "user", "content": msg}],
        output_config={"format": {"type": "json_schema", "schema": _JUDGE_SCHEMA}})
    obj = json.loads("".join(b.text for b in resp.content if b.type == "text"))
    return (obj["score"] - 1) / 4


def cheapest_below(tier: str, cfg: dict) -> dict | None:
    idx = tier_index(cfg, tier)
    lower = [m for m in cfg["models"] if tier_index(cfg, m["tier"]) < idx]
    return min(lower, key=lambda m: m["price_in"] + m["price_out"]) if lower else None


def validate_sample(requests, cfg, provider, judge=None, sample_rate=None) -> dict:
    """Sample requests, judge whether routing under/over-provisioned.

    `judge(question, answer) -> 0..1` is injectable (tests); defaults to the real LLM judge.
    under = routed answer below quality floor;  over = a cheaper model would also pass.
    """
    rate = sample_rate or cfg["validator"]["sample_rate"]
    floor = (cfg["validator"]["quality_floor"] - 1) / 4
    jm = cfg["validator"]["judge_model"]
    J = judge or (lambda q, a: _judge(q, a, jm))
    sample = requests[::max(1, round(1 / rate))]

    under = over = 0
    for req in sample:
        norm = normalize(req["messages"])
        routed = route(classify(norm["embed_text"], cfg)["tier"], cfg)
        ans = generate(req["messages"], routed["name"], provider)["output"]
        if J(norm["user_text"], ans) < floor:
            under += 1
            continue
        cheaper = cheapest_below(routed["tier"], cfg)
        if cheaper:
            ans2 = generate(req["messages"], cheaper["name"], provider)["output"]
            if J(norm["user_text"], ans2) >= floor:
                over += 1
    n = len(sample) or 1
    return {"sampled": len(sample), "under": under, "over": over,
            "under_rate": round(under / n, 3), "over_rate": round(over / n, 3)}


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def load_requests(path: str) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def cmd_demo(args, cfg):
    reqs = load_requests(args.requests)
    cache = SemanticCache(cfg) if args.cache else None
    passes = 2 if args.twice else 1
    recs = []
    for _ in range(passes):
        recs = [route_request(r, cfg, args.provider, cache, args.compress, args.db) for r in reqs]

    print(f"\n=== LLM Cost Autopilot -- demo (provider={args.provider}"
          f"{', cache' if args.cache else ''}{', 2nd pass' if args.twice else ''}) ===")
    print(f"{'id':<5}{'expected':<11}{'routed':<11}{'model':<20}{'cost':>11}{'opus':>11}{'note':>10}")
    for r in recs:
        note = "CACHE HIT" if r["from_cache"] else provision(cfg, r["tier"], r["expected"])
        print(f"{r['request_id']:<5}{str(r['expected']):<11}{r['tier']:<11}{r['model']:<20}"
              f"{'$'+format(r['cost_usd'],'.6f'):>11}{'$'+format(r['baseline_usd'],'.6f'):>11}{note:>10}")

    routed = sum(r["cost_usd"] for r in recs)
    base = sum(r["baseline_usd"] for r in recs)
    live = [r for r in recs if not r["from_cache"]]
    hits = [r for r in recs if r["from_cache"]]
    match = sum(1 for r in live if r["expected"] == r["tier"])
    under = sum(1 for r in live if provision(cfg, r["tier"], r["expected"]) == "under")
    over = sum(1 for r in live if provision(cfg, r["tier"], r["expected"]) == "over")

    print("\n--- totals ---")
    print(f"requests:         {len(recs)}")
    print(f"routed cost:      ${routed:.6f}")
    print(f"all-Opus cost:    ${base:.6f}   (baseline)")
    print(f"saved:            ${base - routed:.6f}  ({(base-routed)/base*100 if base else 0:.0f}%)")
    print(f"tier match:       {match}/{len(live)}   under-provision {under}   over-provision {over}")
    if args.cache:
        saved_cache = sum(r["cost_saved"] for r in hits)
        print(f"cache:            {len(hits)} hits / {len(recs)}  "
              f"({len(hits)/len(recs)*100:.0f}%),  ${saved_cache:.6f} saved by cache")


def cmd_route(args, cfg):
    req = {"id": "cli", "messages": [{"role": "user", "content": args.prompt}]}
    r = route_request(req, cfg, args.provider, db_path=args.db)
    print(f"tier={r['tier']} (score {r.get('score')}) -> {r['model']}  "
          f"cost ${r['cost_usd']:.6f} (opus ${r['baseline_usd']:.6f})")
    print(r["output"])


def cmd_validate(args, cfg):
    if args.provider != "anthropic":
        print("validate uses a real LLM judge; run with --provider anthropic")
        return
    stats = validate_sample(load_requests(args.requests), cfg, args.provider)
    print(f"validated {stats['sampled']} sampled requests: "
          f"under-provision {stats['under']} ({stats['under_rate']:.0%}), "
          f"over-provision {stats['over']} ({stats['over_rate']:.0%})")


def main():
    try:                                   # unicode-safe stdout on Windows consoles
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="LLM Cost Autopilot")
    ap.add_argument("command", choices=["demo", "route", "validate"])
    ap.add_argument("prompt", nargs="?")
    ap.add_argument("--provider", choices=["mock", "anthropic"], default="mock")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--requests", default="requests.jsonl")
    ap.add_argument("--db", default="autopilot.db")
    ap.add_argument("--cache", action="store_true", help="enable the semantic cache")
    ap.add_argument("--compress", action="store_true", help="enable heuristic prompt compression")
    ap.add_argument("--twice", action="store_true", help="run the batch twice (shows cache hits)")
    args = ap.parse_args()

    load_dotenv()
    cfg = load_config(args.config)
    {"demo": cmd_demo, "route": cmd_route, "validate": cmd_validate}[args.command](args, cfg)


if __name__ == "__main__":
    main()
