"""Embedding backends for Method 2 (Ollama nomic-embed-text + CI mock)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import urllib.error
import urllib.request
from typing import List, Optional, Protocol, Sequence, runtime_checkable

from llm_tester.artifact_trust.cache import ResponseCache

DEFAULT_EMBED_MODEL = os.environ.get("ARTIFACT_TRUST_EMBED_MODEL", "nomic-embed-text")


@runtime_checkable
class Embedder(Protocol):
    def embed(self, text: str) -> List[float]: ...


def cosine_distance(a: Sequence[float], b: Sequence[float]) -> float:
    """1 − cosine similarity; 0 if identical, 1 if orthogonal/empty mismatch."""
    if not a and not b:
        return 0.0
    if not a or not b or len(a) != len(b):
        return 1.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na <= 0.0 or nb <= 0.0:
        return 1.0
    sim = dot / (math.sqrt(na) * math.sqrt(nb))
    sim = max(-1.0, min(1.0, sim))
    return float(1.0 - sim)


class MockEmbedder:
    """Deterministic bag-of-hash embedding for CI / offline tests."""

    name = "mock"
    model = "mock"

    def __init__(
        self,
        *,
        dim: int = 64,
        seed: int = 0,
        cache: Optional[ResponseCache] = None,
    ) -> None:
        self.dim = int(dim)
        self.seed = int(seed)
        self.cache = cache
        self.calls = 0
        self.cache_hits = 0

    def embed(self, text: str) -> List[float]:
        if self.cache is not None:
            hit = self.cache.get(self.model, text or "")
            if hit is not None:
                self.cache_hits += 1
                return list(hit)
        self.calls += 1
        vec = [0.0] * self.dim
        tokens = (text or "").lower().split()
        if not tokens:
            tokens = ["_empty_"]
        for tok in tokens:
            digest = hashlib.sha256(f"{self.seed}:{tok}".encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        out = [v / norm for v in vec]
        if self.cache is not None:
            self.cache.set(self.model, text or "", out)
        return out


class OllamaEmbedder:
    """Local Ollama ``/api/embeddings`` client (default ``nomic-embed-text``)."""

    name = "ollama"

    def __init__(
        self,
        *,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: float = 60.0,
        cache: Optional[ResponseCache] = None,
    ) -> None:
        self.model = model or DEFAULT_EMBED_MODEL
        self.base_url = (
            base_url
            or os.environ.get("OLLAMA_HOST")
            or "http://127.0.0.1:11434"
        ).rstrip("/")
        self.timeout = float(timeout)
        self.cache = cache
        self.calls = 0
        self.cache_hits = 0

    def embed(self, text: str) -> List[float]:
        if self.cache is not None:
            hit = self.cache.get(self.model, text or "")
            if hit is not None:
                self.cache_hits += 1
                return list(hit)
        self.calls += 1
        payload = json.dumps({"model": self.model, "prompt": text or ""}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/embeddings",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"Ollama embeddings failed at {self.base_url}: {exc}"
            ) from exc
        emb = data.get("embedding")
        if not isinstance(emb, list) or not emb:
            raise RuntimeError(f"Ollama embeddings response missing embedding: {data!r}")
        out = [float(x) for x in emb]
        if self.cache is not None:
            self.cache.set(self.model, text or "", out)
        return out


def build_embedder(name: str = "mock", **kwargs) -> Embedder:
    key = (name or "mock").lower().strip()
    cache = kwargs.get("cache")
    if key in ("mock", "ci", "offline"):
        return MockEmbedder(
            dim=int(kwargs.get("dim", 64)),
            seed=int(kwargs.get("seed", 0)),
            cache=cache,
        )
    if key in ("ollama", "nomic", "nomic-embed-text"):
        return OllamaEmbedder(
            model=kwargs.get("model") or DEFAULT_EMBED_MODEL,
            base_url=kwargs.get("base_url"),
            timeout=float(kwargs.get("timeout", 60.0)),
            cache=cache,
        )
    raise ValueError(f"Unknown embedder {name!r}; choose mock|ollama")
