from __future__ import annotations

import hashlib
import math
import re
from abc import ABC, abstractmethod

import httpx

from ..config import Settings


class Embedder(ABC):
    @property
    @abstractmethod
    def dim(self) -> int: ...

    @abstractmethod
    async def embed(self, texts: list[str]) -> list[list[float]]: ...


class HashingEmbedder(Embedder):
    """Deterministic local embedder for environments without an LLM API key.

    Uses the hashing trick (Weinberger et al., 2009) over character 3..5-grams
    plus word unigrams/bigrams. Each n-gram is hashed into one of `dim`
    buckets with a sign drawn from a second hash to reduce collision bias.
    L2-normalised so cosine similarity = dot product.

    Quality is meaningfully worse than a neural embedder, but the BM25 + RRF
    combo carries most of the recall weight, and unit tests still pass.
    """

    def __init__(self, dim: int = 256):
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def _embed_one(self, text: str) -> list[float]:
        v = [0.0] * self._dim
        text_norm = text.lower()
        words = re.findall(r"[\w']+", text_norm)
        ngrams: list[str] = list(words)
        ngrams.extend(f"{a}_{b}" for a, b in zip(words, words[1:]))
        s = text_norm[:256]
        for n in (3, 4, 5):
            ngrams.extend(s[i : i + n] for i in range(len(s) - n + 1))
        for tok in ngrams:
            h = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(h[:4], "little") % self._dim
            sign = 1.0 if (h[4] & 1) == 0 else -1.0
            v[idx] += sign
        norm = math.sqrt(sum(x * x for x in v))
        if norm > 0:
            v = [x / norm for x in v]
        return v


class OpenAIEmbedder(Embedder):
    def __init__(self, settings: Settings):
        self.settings = settings
        self.api_key = settings.openai_api_key or ""
        self.base_url = settings.openai_base_url.rstrip("/")
        self.model = settings.embedding_model
        self._dim = settings.embedding_dim
        self._client = httpx.AsyncClient(timeout=settings.embedding_timeout_s)

    @property
    def dim(self) -> int:
        return self._dim

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        resp = await self._client.post(
            f"{self.base_url}/embeddings",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": self.model, "input": texts},
        )
        resp.raise_for_status()
        data = resp.json()
        return [item["embedding"] for item in data["data"]]

    async def aclose(self) -> None:
        await self._client.aclose()


def make_embedder(settings: Settings) -> Embedder:
    if settings.embedding_provider == "openai" and settings.openai_api_key:
        return OpenAIEmbedder(settings)
    return HashingEmbedder(dim=settings.embedding_dim)
