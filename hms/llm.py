"""OpenAI-compatible chat client with token/latency accounting and a response cache.

Every request is cached on disk (runs/cache) keyed by a hash of the full request,
so re-running an experiment replays the saved responses exactly and costs nothing.
Set HMS_OFFLINE=1 to forbid network calls (replay-only).
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import threading
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

MODELS = {
    # alias: (provider, model id, list price USD per 1M input, per 1M output)
    "A": ("openai", "gpt-4.1-mini-2025-04-14", 0.40, 1.60),
    "B": ("openai", "gpt-4o-mini-2024-07-18", 0.15, 0.60),
}
PROVIDERS = {
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY"),
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
}
RPM = {"gemini": 24, "openai": 1500, "groq": 20}
CACHE_DIR = Path(__file__).resolve().parents[1] / "runs" / "cache"
_clients = {}
_lock = threading.Lock()
_sema = {}
_last_start = {}


def _throttle(model, provider):
    """Space request starts per model to stay under the provider's requests-per-minute limit."""
    gap = 60.0 / RPM[provider]
    with _lock:
        now = time.monotonic()
        t = max(now, _last_start.get(model, 0.0) + gap)
        _last_start[model] = t
    if t > now:
        time.sleep(t - now)
    return t - now


def _client(provider):
    from openai import OpenAI
    with _lock:
        if provider not in _clients:
            base, env = PROVIDERS[provider]
            _clients[provider] = OpenAI(base_url=base, api_key=os.environ.get(env, "missing"), max_retries=0, timeout=120)
        return _clients[provider]


class Budget(Exception):
    pass


class LLM:
    """One logical model alias. Usage accumulates per run via a Meter."""

    def __init__(self, alias):
        self.alias = alias
        self.provider, self.model, self.p_in, self.p_out = MODELS[alias]

    def chat(self, messages, tools=None, seed=0, meter=None, temperature=0.0, max_tokens=1500):
        req = {"model": self.model, "messages": messages, "temperature": temperature,
               "seed": seed, "max_tokens": max_tokens}
        if tools:
            req["tools"] = tools
            req["tool_choice"] = "auto"
        key = hashlib.sha256(json.dumps(req, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        path = CACHE_DIR / key[:2] / f"{key}.json"
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
        else:
            if os.environ.get("HMS_OFFLINE") == "1":
                raise RuntimeError("offline mode: response not in cache")
            send = dict(req)
            if self.provider == "gemini":
                send.pop("seed")   # Gemini's OpenAI endpoint rejects `seed`; it stays in the cache key
            data = self._call(send)
            path.parent.mkdir(parents=True, exist_ok=True)
            # First writer wins: two parallel runs can send the identical request at the same time
            # (e.g. the model-B matching agent in MAS-B and MAS-matchB). Both must then continue with
            # the response that is stored, otherwise one of them cannot be replayed exactly.
            try:
                with open(path, "x", encoding="utf-8") as f:
                    f.write(json.dumps(data, ensure_ascii=False))
            except FileExistsError:
                data = json.loads(path.read_text(encoding="utf-8"))
        if meter is not None:
            meter.add(self, data)
        return data["message"]

    def _call(self, req):
        with _lock:
            sema = _sema.setdefault(self.model, threading.Semaphore(12))
        wait_total, delay = 0.0, 8.0
        for attempt in range(14):
            with sema:
                wait_total += _throttle(self.model, self.provider)
                t0 = time.perf_counter()
                try:
                    r = _client(self.provider).chat.completions.create(**req)
                    lat = time.perf_counter() - t0
                    m = r.choices[0].message.model_dump(exclude_none=True)
                    msg = {"role": "assistant", "content": m.get("content") or ""}
                    if m.get("extra_content"):
                        msg["extra_content"] = m["extra_content"]
                    if m.get("tool_calls"):
                        # keep provider extras (e.g. Gemini thought signatures), they must be sent back
                        msg["tool_calls"] = [{k: v for k, v in tc.items() if k in ("id", "type", "function", "extra_content")}
                                             for tc in m["tool_calls"]]
                    u = r.usage
                    return {"message": msg, "latency_s": lat, "rate_limit_wait_s": wait_total,
                            "usage": {"in": u.prompt_tokens,   # out includes any hidden reasoning tokens
                                      "out": (u.total_tokens - u.prompt_tokens) if u.total_tokens else u.completion_tokens},
                            "finish_reason": r.choices[0].finish_reason, "model": r.model,
                            "system_fingerprint": getattr(r, "system_fingerprint", None)}
                except Exception as e:  # rate limits / transient errors: back off and retry
                    err, exc = str(e), e
            status = getattr(exc, "status_code", None)
            if "no credits" in err.lower() or "insufficient_quota" in err.lower() or "per day" in err.lower()                     or "PerDay" in err or "per day" in str(getattr(exc, "body", "")).lower():
                raise RuntimeError(f"quota exhausted: {err[:300]}")
            if status in (400, 401, 403, 404) and "rate" not in err.lower():
                if status == 400 and ("tool" in err.lower() or "failed_generation" in err.lower()):
                    # provider rejected a malformed tool call: surface as a plain message
                    return {"message": {"role": "assistant", "content": f"[provider error: {err[:300]}]"},
                            "latency_s": time.perf_counter() - t0, "rate_limit_wait_s": wait_total,
                            "usage": {"in": 0, "out": 0}, "finish_reason": "error", "model": self.model,
                            "provider_error": err[:500]}
                raise exc
            sl = delay + random.random()
            time.sleep(sl)
            wait_total += sl
            delay = min(delay * 1.8, 60)
        raise RuntimeError(f"LLM call failed after retries: {err[:300]}")


class Meter:
    """Per-run accounting: LLM calls, tokens, cost, latency (excluding rate-limit waits)."""

    def __init__(self, token_budget=60000):
        self.calls = 0
        self.tok_in = 0
        self.tok_out = 0
        self.cost = 0.0
        self.latency = 0.0
        self.wait = 0.0
        self.by_role = {}
        self.role = "agent"
        self.budget = token_budget
        self.errors = 0

    def add(self, llm, data):
        self.calls += 1
        u = data["usage"]
        self.tok_in += u["in"]
        self.tok_out += u["out"]
        self.cost += u["in"] * llm.p_in / 1e6 + u["out"] * llm.p_out / 1e6
        self.latency += data["latency_s"]
        self.wait += data.get("rate_limit_wait_s", 0.0)
        self.errors += int(data.get("finish_reason") == "error")
        r = self.by_role.setdefault(self.role, {"calls": 0, "tokens": 0})
        r["calls"] += 1
        r["tokens"] += u["in"] + u["out"]
        if self.tok_in + self.tok_out > self.budget:
            raise Budget(f"token budget {self.budget} exceeded")

    def summary(self):
        return {"llm_calls": self.calls, "tokens_in": self.tok_in, "tokens_out": self.tok_out,
                "tokens": self.tok_in + self.tok_out, "cost_usd": round(self.cost, 6),
                "llm_latency_s": round(self.latency, 3), "rate_limit_wait_s": round(self.wait, 2),
                "provider_errors": self.errors, "by_role": self.by_role}
