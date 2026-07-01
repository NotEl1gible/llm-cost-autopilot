"""Offline unit tests for the Cost Autopilot (no API calls, mock provider/embedder)."""
import time
from pathlib import Path
from types import SimpleNamespace

import autopilot as A

HERE = Path(__file__).parent
CFG = A.load_config(str(HERE / "config.yaml"))


def msg(user, system=None):
    m = [{"role": "user", "content": user}]
    if system:
        m.insert(0, {"role": "system", "content": system})
    return m


# --- classifier ---
def test_classify_cheap_vs_expensive():
    cheap = A.classify("what is the capital of france?", CFG)
    hard = A.classify("design a distributed rate limiter and discuss the trade-off, step by step", CFG)
    assert cheap["tier"] == "cheap"
    assert hard["tier"] == "expensive"
    assert hard["score"] > cheap["score"]


# --- router policy: cheapest model whose tier >= needed ---
def test_router_policy():
    assert A.route("cheap", CFG)["name"] == "claude-haiku-4-5"
    assert A.route("mid", CFG)["name"] == "claude-sonnet-4-6"
    assert A.route("expensive", CFG)["name"] == "claude-opus-4-8"


def test_cost_and_savings():
    haiku = A.registry_of(CFG)["claude-haiku-4-5"]
    opus = A.registry_of(CFG)["claude-opus-4-8"]
    assert A.cost(haiku, 1_000_000, 0) == 1.0
    assert A.cost(opus, 0, 1_000_000) == 25.0
    assert A.cost(haiku, 100, 100) < A.cost(opus, 100, 100)   # routing cheap saves


# --- scope isolation: same question, different system -> different scope ---
def test_scope_isolation():
    a = A.scope_of(A.normalize(msg("reset password", system="bot A")), CFG)
    b = A.scope_of(A.normalize(msg("reset password", system="bot B")), CFG)
    assert a != b


# --- semantic cache: hit on identical, miss on unrelated / wrong scope ---
def test_cache_hit_and_miss():
    cache = A.SemanticCache(CFG)
    now = time.time()
    nz = A.normalize(msg("how do I reset my password"))
    scope = A.scope_of(nz, CFG)
    assert cache.lookup(nz["embed_text"], scope, now) is None          # empty
    cache.store(nz["embed_text"], scope, "answer", "claude-haiku-4-5", 10, 5, now)
    hit = cache.lookup(nz["embed_text"], scope, now)                   # identical -> hit
    assert hit and hit["similarity"] >= CFG["cache"]["similarity_threshold"]
    other = A.normalize(msg("what is the tallest mountain on earth"))
    assert cache.lookup(other["embed_text"], A.scope_of(other, CFG), now) is None
    assert cache.lookup(nz["embed_text"], "different_scope", now) is None


def test_cache_ttl_expiry():
    cache = A.SemanticCache(CFG)
    nz = A.normalize(msg("hello world"))
    scope = A.scope_of(nz, CFG)
    old = time.time() - CFG["cache"]["ttl_seconds"] - 1
    cache.store(nz["embed_text"], scope, "a", "claude-haiku-4-5", 1, 1, old)
    assert cache.lookup(nz["embed_text"], scope, time.time()) is None  # expired


# --- provision / regret labeling ---
def test_provision():
    assert A.provision(CFG, "cheap", "mid") == "under"
    assert A.provision(CFG, "expensive", "mid") == "over"
    assert A.provision(CFG, "mid", "mid") == "ok"
    assert A.provision(CFG, "cache", "mid") == "n/a"


# --- compression: collapses whitespace, truncates history ---
def test_compress():
    msgs = [{"role": "user", "content": f"turn {i}   with   spaces"} for i in range(10)]
    new, saved = A.compress(msgs, keep_turns=6)
    assert len(new) == 6
    assert saved > 0


# --- end-to-end pipeline on mock ---
def test_pipeline_mock():
    req = {"id": "t", "expected_tier": "cheap", "messages": msg("what is 2 + 2?")}
    r = A.route_request(req, CFG, "mock")
    assert r["tier"] == "cheap" and r["model"] == "claude-haiku-4-5"
    assert r["cost_usd"] < r["baseline_usd"]          # cheaper than all-Opus
    assert r["from_cache"] == 0 and r["error"] is None


def test_pipeline_cache_second_call_free():
    cache = A.SemanticCache(CFG)
    req = {"id": "t", "messages": msg("explain how a hash map works")}
    first = A.route_request(req, CFG, "mock", cache=cache)
    second = A.route_request(req, CFG, "mock", cache=cache)
    assert first["from_cache"] == 0
    assert second["from_cache"] == 1 and second["cost_usd"] == 0.0 and second["cost_saved"] > 0


# --- validation loop: regret-counting logic (judge injected, no API) ---
def test_validate_sample_logic():
    reqs = A.load_requests(str(HERE / "requests.jsonl"))
    good = A.validate_sample(reqs, CFG, "mock", judge=lambda q, a: 1.0, sample_rate=1.0)
    bad = A.validate_sample(reqs, CFG, "mock", judge=lambda q, a: 0.0, sample_rate=1.0)
    assert good["under"] == 0 and good["over"] > 0        # everything passes -> cheaper suffices
    assert bad["under"] == good["sampled"] and bad["over"] == 0   # nothing passes -> all under
