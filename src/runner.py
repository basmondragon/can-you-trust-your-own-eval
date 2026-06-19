"""Pluggable model backends.

Local Ollama now; an OpenAI-compatible backend (vLLM/TGI on the incoming DGX)
is provided so the same experiment driver scales to bigger models unchanged.

Reproducibility: every generation records the resolved model *digest* (Ollama)
or model id (OpenAI-compatible) so a result file pins exactly which weights ran.
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Optional

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


@dataclass
class GenResult:
    text: str
    model: str
    digest: str = ""
    ok: bool = True
    error: str = ""
    raw: dict = field(default_factory=dict)


class ModelRunner:
    """Abstract generation backend."""

    def generate(
        self,
        model: str,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        seed: Optional[int] = None,
    ) -> GenResult:
        raise NotImplementedError

    def resolve_digest(self, model: str) -> str:  # pragma: no cover - backend specific
        return ""


def _strip_thinking(text: str) -> str:
    """Remove <think>...</think> spans some reasoning models emit."""
    return _THINK_RE.sub("", text).strip()


class OllamaRunner(ModelRunner):
    def __init__(self, host: str = os.environ.get("OLLAMA_HOST", "http://localhost:11434"),
                 timeout: int = 600):
        self.host = host.rstrip("/")
        self.timeout = timeout
        self._digest_cache: dict[str, str] = {}

    def _post(self, path: str, payload: dict) -> dict:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.host + path, data=data, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _get(self, path: str) -> dict:
        req = urllib.request.Request(self.host + path)
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def list_models(self) -> dict[str, str]:
        """Return {name: digest} for installed models."""
        out: dict[str, str] = {}
        try:
            tags = self._get("/api/tags")
            for m in tags.get("models", []):
                out[m["name"]] = m.get("digest", "")[:19]
        except urllib.error.URLError:
            pass
        return out

    def resolve_digest(self, model: str) -> str:
        if model not in self._digest_cache:
            self._digest_cache = self.list_models()
        return self._digest_cache.get(model, "")

    def generate(
        self,
        model: str,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        seed: Optional[int] = None,
    ) -> GenResult:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        options = {"temperature": temperature, "num_predict": max_tokens}
        if seed is not None:
            options["seed"] = seed
        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": options,
            "think": False,  # ignored by non-reasoning models
        }
        try:
            resp = self._post("/api/chat", payload)
            text = resp.get("message", {}).get("content", "")
            return GenResult(
                text=_strip_thinking(text),
                model=model,
                digest=self.resolve_digest(model),
                ok=True,
                raw={k: resp.get(k) for k in ("eval_count", "prompt_eval_count")},
            )
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            return GenResult(text="", model=model, ok=False, error=repr(e))


class OpenAICompatRunner(ModelRunner):
    """For vLLM/TGI (OpenAI-compatible /v1/chat/completions) on the DGX."""

    def __init__(self, base_url: str, api_key: str = "EMPTY", timeout: int = 600):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def generate(
        self,
        model: str,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        seed: Optional[int] = None,
    ) -> GenResult:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if seed is not None:
            payload["seed"] = seed
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + "/v1/chat/completions",
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            text = body["choices"][0]["message"]["content"]
            return GenResult(text=_strip_thinking(text), model=model, digest=model, ok=True)
        except (urllib.error.URLError, KeyError, IndexError, TypeError,
                TimeoutError, json.JSONDecodeError) as e:
            return GenResult(text="", model=model, ok=False, error=repr(e))


def _largest_compilable(snippet: str, entry_point: str) -> str:
    """Largest line-prefix of `snippet` that compiles and defines entry_point.

    Robust to trailing prose that reasoning models append after the function
    (shrinks from the end until the remainder is valid Python).
    """
    lines = snippet.splitlines()
    for end in range(len(lines), 0, -1):
        cand = "\n".join(lines[:end]).strip()
        if f"def {entry_point}" not in cand:
            continue
        try:
            compile(cand, "<cand>", "exec")
            return cand
        except SyntaxError:
            continue
    return ""


def extract_code(text: str, entry_point: str = "solve") -> str:
    """Pull a Python solution out of a model response.

    Prefers the LAST fenced ```python block defining the entry point (reasoning
    models put the final answer last), then any fenced block, then the raw text
    from the last `def entry_point` onward — each validated by compile-and-shrink.
    Returns '' if nothing usable.
    """
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL)
    for b in reversed(blocks):
        if f"def {entry_point}" in b:
            c = _largest_compilable(b, entry_point)
            if c:
                return c
    for b in reversed(blocks):
        c = _largest_compilable(b, entry_point)
        if c:
            return c
    if f"def {entry_point}" in text:
        idx = text.rfind(f"def {entry_point}")
        return _largest_compilable(text[idx:], entry_point)
    return ""
