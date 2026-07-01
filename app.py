"""
OpenAI-compatible gateway around the Cost Autopilot pipeline.

The caller sends a normal /v1/chat/completions request (the `model` field is
ignored — the autopilot picks the cheapest capable one). The response is
OpenAI-shaped plus an `x_autopilot` block and X-Autopilot-* headers that report
which model was chosen, the cost, and how much was saved vs all-Opus.

Run:  uvicorn app:app --reload           # provider=mock by default (no key)
      AUTOPILOT_PROVIDER=anthropic uvicorn app:app
"""
import os
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

import autopilot as A

CFG = A.load_config(os.environ.get("AUTOPILOT_CONFIG", "config.yaml"))
PROVIDER = os.environ.get("AUTOPILOT_PROVIDER", "mock")
DB = os.environ.get("AUTOPILOT_DB", "autopilot.db")
CACHE = A.SemanticCache(CFG) if os.environ.get("AUTOPILOT_CACHE", "1") == "1" else None

app = FastAPI(title="LLM Cost Autopilot")


@app.get("/healthz")
def health():
    return {"status": "ok", "provider": PROVIDER,
            "models": [m["name"] for m in CFG["models"]], "cache": CACHE is not None}


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()
    req = {"id": body.get("id", "req"), "messages": body.get("messages", []),
           "no_cache": body.get("no_cache", False)}
    r = A.route_request(req, CFG, PROVIDER, cache=CACHE,
                        use_compress=body.get("compress", False), db_path=DB)
    saved = round(r["baseline_usd"] - r["cost_usd"], 8)

    resp = {
        "id": "chatcmpl-" + uuid.uuid4().hex[:12],
        "object": "chat.completion",
        "created": int(time.time()),
        "model": r["model"],
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": r["output"]}}],
        "usage": {"prompt_tokens": r["tokens_in"], "completion_tokens": r["tokens_out"],
                  "total_tokens": r["tokens_in"] + r["tokens_out"]},
        "x_autopilot": {"tier": r["tier"], "from_cache": bool(r["from_cache"]),
                        "cost_usd": r["cost_usd"], "baseline_usd": r["baseline_usd"],
                        "saved_usd": saved, "latency_ms": r["latency_ms"]},
    }
    headers = {"X-Autopilot-Model": r["model"], "X-Autopilot-Tier": str(r["tier"]),
               "X-Autopilot-Cost-USD": str(r["cost_usd"]), "X-Autopilot-Saved-USD": str(saved),
               "X-Autopilot-Cache": "hit" if r["from_cache"] else "miss"}
    return JSONResponse(resp, headers=headers)
