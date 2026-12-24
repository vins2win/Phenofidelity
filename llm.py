"""Cached, resumable, concurrent client for an OpenAI-compatible LLM gateway (e.g. LiteLLM on localhost:4000).

Responses are cached in SQLite by sha256(model, messages, params), so re-runs are free and an interrupted run
resumes where it stopped. Temperature is 0 (reasoning models: provider default); identical prompts across mutation
arms are answered once.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx

DEFAULT_URL = os.environ.get("PF_LLM_URL", "http://localhost:4000/v1")
# Reasoning models reject temperature and spend completion tokens on hidden reasoning: no temperature (the
# response cache provides reproducibility instead) and a larger completion budget.
REASONING_PREFIXES = ("gpt-5", "o1", "o3", "o4")


def is_reasoning(model: str) -> bool:
    return model.startswith(REASONING_PREFIXES)


class LLMClient:
    def __init__(self, model: str, cache_path: str, url: str = DEFAULT_URL, concurrency: int = 16,
                 max_tokens: int | None = None, timeout: float = 300.0, api_key: str | None = None):
        if max_tokens is None:
            max_tokens = 4000 if is_reasoning(model) else 400
        self.model, self.url, self.concurrency, self.max_tokens = model, url.rstrip("/"), concurrency, max_tokens
        key = api_key or os.environ.get("PF_LLM_KEY") or os.environ.get("LITELLM_API_KEY")
        headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})}
        self.http = httpx.Client(timeout=timeout, headers=headers,
                                 limits=httpx.Limits(max_connections=concurrency * 2))
        self.db = sqlite3.connect(cache_path, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS cache (k TEXT PRIMARY KEY, model TEXT, content TEXT, "
                        "prompt_tokens INT, completion_tokens INT, latency REAL, ts REAL)")
        self.lock = threading.Lock()
        self.stats = {"calls": 0, "hits": 0, "errors": 0, "prompt_tokens": 0, "completion_tokens": 0}

    def key(self, messages) -> str:
        blob = json.dumps({"m": self.model, "msg": messages, "t": 0, "mt": self.max_tokens}, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    def _cached(self, k):
        with self.lock:
            row = self.db.execute("SELECT content FROM cache WHERE k=?", (k,)).fetchone()
        return None if row is None else row[0]

    def _call(self, messages) -> tuple[str, dict, float]:
        body = {"model": self.model, "messages": messages}
        if is_reasoning(self.model):
            body["max_completion_tokens"] = self.max_tokens
        else:
            body.update(temperature=0, max_tokens=self.max_tokens)
        delay = 2.0
        for attempt in range(8):
            t = time.perf_counter()
            try:
                r = self.http.post(f"{self.url}/chat/completions", json=body)
                if r.status_code == 200:
                    d = r.json()
                    choices = d.get("choices") or []
                    if choices:
                        return ((choices[0].get("message") or {}).get("content") or "",
                                d.get("usage") or {}, time.perf_counter() - t)
                    # empty choices (filtered / upstream glitch): retry, then give up as a failed prompt
                elif r.status_code not in (408, 409, 429, 500, 502, 503, 504):
                    raise RuntimeError(f"LLM gateway HTTP {r.status_code}: {r.text[:300]}")
            except (httpx.TransportError, httpx.TimeoutException, ValueError):
                pass
            if attempt == 7:
                break
            time.sleep(delay)
            delay = min(delay * 2, 60)
        raise RuntimeError("LLM gateway: retries exhausted")

    def complete(self, messages) -> str:
        k = self.key(messages)
        hit = self._cached(k)
        if hit is not None:
            with self.lock:
                self.stats["hits"] += 1
            return hit
        try:
            content, usage, lat = self._call(messages)
        except Exception:
            with self.lock:
                self.stats["errors"] += 1
            raise
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO cache VALUES (?,?,?,?,?,?,?)",
                            (k, self.model, content, usage.get("prompt_tokens", 0),
                             usage.get("completion_tokens", 0), lat, time.time()))
            self.db.commit()
            self.stats["calls"] += 1
            self.stats["prompt_tokens"] += usage.get("prompt_tokens", 0)
            self.stats["completion_tokens"] += usage.get("completion_tokens", 0)
        return content

    def complete_many(self, prompts: list, progress=None) -> list[str | None]:
        """Deduplicates identical prompts; failed prompts return None (recorded as errors, retried on re-run)."""
        uniq: dict[str, list] = {}
        for i, m in enumerate(prompts):
            uniq.setdefault(self.key(m), [m, []])[1].append(i)
        out: list[str | None] = [None] * len(prompts)

        def work(item):
            msgs, idxs = item
            try:
                c = self.complete(msgs)
            except Exception:
                c = None
            for i in idxs:
                out[i] = c
            return len(idxs)

        done = 0
        with ThreadPoolExecutor(self.concurrency) as ex:
            for n in ex.map(work, uniq.values()):
                done += n
                if progress:
                    progress(done, len(prompts))
        return out


class MockLLM:
    """Deterministic stand-in used by tests: answers with a caller-supplied function of the user prompt."""

    def __init__(self, fn):
        self.fn, self.stats = fn, {"calls": 0, "hits": 0, "errors": 0, "prompt_tokens": 0, "completion_tokens": 0}
        self.model = "mock"

    def complete_many(self, prompts, progress=None):
        self.stats["calls"] += len(prompts)
        return [self.fn(m[-1]["content"]) for m in prompts]
