from __future__ import annotations

import json
import logging
import re
from abc import ABC, abstractmethod

import httpx

from ..config import Settings
from .store import Memory

logger = logging.getLogger(__name__)


class Reranker(ABC):
    """Optional pass after RRF that rescores top-K candidates given the query.

    Cross-encoder rerankers (Sentence-BERT family) score every (query, doc)
    pair jointly, which is more accurate than the bi-encoder cosine that
    drives initial retrieval. We expose the same interface here. The default
    `NoOpReranker` keeps the fused scores untouched — that's what the eval
    sees by default. The `LLMReranker` is an opt-in path that uses the same
    OpenAI/Anthropic key as extraction to rescore via a small structured
    prompt; see CHANGELOG v6 for the A/B numbers.
    """

    @abstractmethod
    async def rerank(
        self,
        query: str,
        candidates: list[tuple[Memory, float]],
        top_k: int = 10,
    ) -> list[tuple[Memory, float]]:
        """Return candidates sorted by reranked score (descending)."""


class NoOpReranker(Reranker):
    async def rerank(
        self,
        query: str,
        candidates: list[tuple[Memory, float]],
        top_k: int = 10,
    ) -> list[tuple[Memory, float]]:
        return candidates


class LLMReranker(Reranker):
    """LLM-based cross-encoder approximation.

    Sends the top-K (key, value) candidates and the query to the LLM in one
    batch and asks for a 0..1 relevance score per candidate. We mix the LLM
    score with the prior fused score so a non-responding LLM can't tank
    retrieval — the new score is `0.5 * fused_norm + 0.5 * llm_score`.
    """

    SYSTEM_PROMPT = """You score how relevant each memory is to the user's query.
Return ONLY a JSON object: {"scores": [{"index": int, "score": number}, ...]}.
Each score is 0.0 (irrelevant) to 1.0 (directly answers the query).
Score on topical and entity overlap, not surface tokens. A memory mentioning
the user's city is relevant to "where do they live" even without the word
"live"."""

    def __init__(self, settings: Settings, top_k: int = 10):
        self.settings = settings
        self.top_k = top_k
        if settings.openai_api_key:
            self._provider = "openai"
            self._api_key = settings.openai_api_key
            self._base_url = settings.openai_base_url.rstrip("/")
            self._model = settings.extraction_model
        elif settings.anthropic_api_key:
            self._provider = "anthropic"
            self._api_key = settings.anthropic_api_key
            self._base_url = settings.anthropic_base_url.rstrip("/")
            self._model = settings.extraction_model_anthropic
        else:
            raise ValueError(
                "LLMReranker requires OPENAI_API_KEY or ANTHROPIC_API_KEY"
            )
        self._client = httpx.AsyncClient(timeout=settings.llm_timeout_s)

    async def rerank(
        self,
        query: str,
        candidates: list[tuple[Memory, float]],
        top_k: int | None = None,
    ) -> list[tuple[Memory, float]]:
        if not candidates:
            return candidates
        k = top_k if top_k is not None else self.top_k
        head = candidates[:k]
        tail = candidates[k:]

        try:
            llm_scores = await self._score_batch(query, [m for m, _ in head])
        except Exception:
            logger.exception("LLM rerank failed; falling back to fused order")
            return candidates

        # Normalise prior fused scores to [0, 1] for fair blending
        prior = [s for _, s in head]
        max_prior = max(prior) if prior else 1.0
        max_prior = max_prior if max_prior > 0 else 1.0

        blended: list[tuple[Memory, float]] = []
        for (mem, fused), llm_s in zip(head, llm_scores):
            blended.append((mem, 0.5 * (fused / max_prior) + 0.5 * llm_s))

        blended.sort(key=lambda t: t[1], reverse=True)
        return blended + tail

    async def _score_batch(
        self, query: str, candidates: list[Memory]
    ) -> list[float]:
        body = "\n".join(
            f"{i}: {m.key} = {m.value}" for i, m in enumerate(candidates)
        )
        user_msg = f"Query: {query}\n\nMemories:\n{body}"

        if self._provider == "openai":
            # Newer OpenAI reasoning models (gpt-5*) reject explicit
            # `temperature` and require `max_completion_tokens` instead
            # of `max_tokens`. Omit temperature entirely for portability;
            # the server-default is fine for a one-shot scoring call.
            # gpt-5* reasoning models burn tokens on internal CoT before
            # emitting the JSON. 512 was empirically too low — bench
            # logs showed empty responses from `gpt-5-mini-2025-08-07`
            # (reranker JSON parse failures). 2048 leaves enough budget
            # for reasoning + a top-K=10 score list.
            payload = {
                "model": self._model,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": self.SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                "max_completion_tokens": 2048,
            }
            resp = await self._client.post(
                f"{self._base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self._api_key}"},
                json=payload,
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
        else:
            resp = await self._client.post(
                f"{self._base_url}/messages",
                headers={
                    "x-api-key": self._api_key,
                    "anthropic-version": "2023-06-01",
                },
                json={
                    "model": self._model,
                    "max_tokens": 512,
                    "system": self.SYSTEM_PROMPT,
                    "messages": [{"role": "user", "content": user_msg + "\n\nReturn only the JSON object."}],
                    "temperature": 0.0,
                },
            )
            resp.raise_for_status()
            blocks = resp.json().get("content", [])
            content = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")

        scores = [0.0] * len(candidates)
        try:
            s = re.sub(r"^```(?:json)?\s*", "", content.strip())
            s = re.sub(r"\s*```$", "", s)
            match = re.search(r"\{.*\}", s, re.DOTALL)
            if match:
                s = match.group(0)
            data = json.loads(s)
            for entry in data.get("scores", []):
                idx = int(entry.get("index", -1))
                score = float(entry.get("score", 0.0))
                if 0 <= idx < len(scores):
                    scores[idx] = max(0.0, min(1.0, score))
        except (json.JSONDecodeError, TypeError, ValueError):
            logger.warning("Could not parse rerank JSON: %s", content[:200])
        return scores

    async def aclose(self) -> None:
        await self._client.aclose()


def make_reranker(settings: Settings) -> Reranker:
    """Factory. Returns NoOpReranker by default; LLMReranker if RERANKER=llm
    AND a valid API key is set."""
    if settings.reranker == "llm" and (
        settings.openai_api_key or settings.anthropic_api_key
    ):
        try:
            return LLMReranker(settings)
        except ValueError:
            logger.warning("LLMReranker requested but no API key; using NoOpReranker")
            return NoOpReranker()
    return NoOpReranker()
