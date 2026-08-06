"""Pluggable model backends.

Local Ollama now; an OpenAI-compatible backend (vLLM/TGI on the DGX) is provided
so the same experiment driver scales to bigger models unchanged.

Reproducibility: every generation records the resolved model *digest* (Ollama) or
served model id / revision (OpenAI-compatible) so a result file pins exactly which
weights ran, and the completion's ``finish_reason``/token usage so a truncated
generation is never silently graded as an incapable one.

Transient HTTP failures (429/5xx, resets, timeouts) are retried with exponential
backoff+jitter before a generation is marked ``ok=False``; the driver treats an
``ok=False`` cache entry as a miss so a flaky night never bakes in a silent zero.
"""
from __future__ import annotations

import http.client
import json
import os
import random
import re
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Optional

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)

# Transient network faults worth retrying (a busy vLLM server drops these).
_TRANSIENT = (urllib.error.URLError, TimeoutError, ConnectionError,
              http.client.IncompleteRead, socket.timeout)
_RETRY_STATUS = {429, 500, 502, 503, 504}


@dataclass
class GenResult:
    text: str
    model: str
    digest: str = ""
    ok: bool = True
    error: str = ""
    finish_reason: str = ""
    completion_tokens: int = 0
    raw: dict = field(default_factory=dict)


def _request(req: urllib.request.Request, timeout: int, attempts: int = 5) -> dict:
    """POST/GET with retry+backoff on transient failures. Raises on final failure."""
    last = None
    for i in range(attempts):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            last = e
            if e.code not in _RETRY_STATUS or i == attempts - 1:
                raise
        except _TRANSIENT as e:
            last = e
            if i == attempts - 1:
                raise
        time.sleep(0.5 * (2 ** i) + random.random() * 0.3)
    raise last  # pragma: no cover


class ModelRunner:
    """Abstract generation backend."""

    def generate(self, model, prompt, system=None, temperature=0.2,
                 max_tokens=1024, seed=None) -> GenResult:
        raise NotImplementedError

    def resolve_digest(self, model: str) -> str:  # pragma: no cover - backend specific
        return ""


def _strip_thinking(text: str) -> str:
    """Remove <think>...</think> spans some reasoning models emit. If an *unclosed*
    <think> remains (e.g. a reasoning model truncated mid-thought), drop from it to
    the end so the leftover tag can't poison code extraction — such a generation has
    no final answer and should score as a truncation, handled by the caller."""
    text = _THINK_RE.sub("", text)
    if "<think>" in text:
        text = text[: text.index("<think>")]
    return text.strip()


class OllamaRunner(ModelRunner):
    def __init__(self, host: str = os.environ.get("OLLAMA_HOST", "http://localhost:11434"),
                 timeout: int = 600):
        self.host = host.rstrip("/")
        self.timeout = timeout
        self._digest_cache: dict[str, str] = {}

    def _post(self, path: str, payload: dict) -> dict:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.host + path, data=data, headers={"Content-Type": "application/json"})
        return _request(req, self.timeout)

    def _get(self, path: str) -> dict:
        req = urllib.request.Request(self.host + path)
        return _request(req, 30, attempts=2)

    def list_models(self) -> dict[str, str]:
        out: dict[str, str] = {}
        try:
            tags = self._get("/api/tags")
            for m in tags.get("models", []):
                out[m["name"]] = m.get("digest", "")[:19]
        except (urllib.error.URLError, OSError):
            pass
        return out

    def resolve_digest(self, model: str) -> str:
        if model not in self._digest_cache:
            self._digest_cache = self.list_models()
        return self._digest_cache.get(model, "")

    def generate(self, model, prompt, system=None, temperature=0.2,
                 max_tokens=1024, seed=None) -> GenResult:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        options = {"temperature": temperature, "num_predict": max_tokens}
        if seed is not None:
            options["seed"] = seed
        payload = {"model": model, "messages": messages, "stream": False,
                   "options": options, "think": False}
        try:
            resp = self._post("/api/chat", payload)
            text = resp.get("message", {}).get("content", "")
            done = resp.get("done_reason", "stop")
            return GenResult(
                text=_strip_thinking(text), model=model,
                digest=self.resolve_digest(model), ok=True,
                finish_reason="length" if done == "length" else (done or "stop"),
                completion_tokens=int(resp.get("eval_count") or 0),
                raw={k: resp.get(k) for k in ("eval_count", "prompt_eval_count")},
            )
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as e:
            return GenResult(text="", model=model, ok=False, error=repr(e))


class OpenAICompatRunner(ModelRunner):
    """For vLLM/TGI (OpenAI-compatible /v1/chat/completions) on the DGX."""

    def __init__(self, base_url: str, api_key: str = "EMPTY", timeout: int = 600):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self._digest_cache: dict[str, str] = {}

    def _headers(self) -> dict:
        return {"Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}"}

    def resolve_digest(self, model: str) -> str:
        """Pin the served weights: GET /v1/models and record the served id plus any
        revision/root the server exposes. Empty string only if the server hides it."""
        if not self._digest_cache:
            try:
                req = urllib.request.Request(self.base_url + "/v1/models", headers=self._headers())
                body = _request(req, 30, attempts=2)
                for m in body.get("data", []):
                    tag = m.get("id", "")
                    for k in ("root", "revision", "created"):
                        if m.get(k):
                            tag += f"@{m[k]}"
                            break
                    self._digest_cache[m.get("id", "")] = tag
            except (urllib.error.URLError, OSError, KeyError):
                self._digest_cache = {"__unavailable__": ""}
        return self._digest_cache.get(model, self._digest_cache.get("__unavailable__", model))

    def _call(self, model, messages, temperature, max_tokens, seed):
        payload = {"model": model, "messages": messages,
                   "temperature": temperature, "max_tokens": max_tokens}
        if seed is not None:
            payload["seed"] = seed
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + "/v1/chat/completions", data=data, headers=self._headers())
        return _request(req, self.timeout)

    def generate(self, model, prompt, system=None, temperature=0.2,
                 max_tokens=1024, seed=None) -> GenResult:
        with_system = ([{"role": "system", "content": system}] if system else []) + \
                      [{"role": "user", "content": prompt}]
        try:
            try:
                body = self._call(model, with_system, temperature, max_tokens, seed)
            except urllib.error.HTTPError as e:
                # Some chat templates (e.g. gemma-2) reject a system role; fold it
                # into the user turn and retry once.
                if e.code == 400 and system:
                    merged = [{"role": "user", "content": f"{system}\n\n{prompt}"}]
                    body = self._call(model, merged, temperature, max_tokens, seed)
                else:
                    raise
            choice = body["choices"][0]
            text = choice["message"]["content"]
            usage = body.get("usage") or {}
            return GenResult(
                text=_strip_thinking(text), model=model,
                digest=self.resolve_digest(model), ok=True,
                finish_reason=choice.get("finish_reason", "") or "",
                completion_tokens=int(usage.get("completion_tokens") or 0),
                raw={"system_fingerprint": body.get("system_fingerprint", "")},
            )
        except (urllib.error.URLError, KeyError, TimeoutError, OSError, json.JSONDecodeError) as e:
            return GenResult(text="", model=model, ok=False, error=repr(e))


# --------------------------------------------------------------------------- #
# Code extraction
# --------------------------------------------------------------------------- #
def _def_matches(text: str, entry_point: str):
    """Positions of genuine `def <entry>(` definitions (word-boundary, not a
    substring, so `def solver` does not satisfy entry_point `solve`)."""
    return list(re.finditer(rf"\bdef\s+{re.escape(entry_point)}\s*\(", text))


def _largest_compilable(snippet: str, entry_point: str) -> str:
    """Largest line-prefix of `snippet` that compiles and defines entry_point.
    Robust to trailing prose reasoning models append (shrinks from the end)."""
    lines = snippet.splitlines()
    for end in range(len(lines), 0, -1):
        cand = "\n".join(lines[:end]).strip()
        if not _def_matches(cand, entry_point):
            continue
        try:
            compile(cand, "<cand>", "exec")
            return cand
        except SyntaxError:
            continue
    return ""


def extract_code(text: str, entry_point: str = "solve") -> str:
    """Pull a Python solution out of a model response.

    Prefers the LAST fenced ```python block that defines the entry point (reasoning
    models put the final answer last), then any fenced block, then the raw text from
    the last real `def entry_point` onward — each validated by compile-and-shrink.
    Entry-point matching is by word boundary, so `def solver` never satisfies
    `solve`. Returns '' if nothing usable.
    """
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL)
    for b in reversed(blocks):
        if _def_matches(b, entry_point):
            c = _largest_compilable(b, entry_point)
            if c:
                return c
    for b in reversed(blocks):
        c = _largest_compilable(b, entry_point)
        if c:
            return c
    matches = _def_matches(text, entry_point)
    if matches:
        return _largest_compilable(text[matches[-1].start():], entry_point)
    return ""
