from __future__ import annotations

import logging
from dataclasses import dataclass

from .embedder import Embedder
from .llm import ExtractedMemory, LLMClient
from .store import Memory, Store

logger = logging.getLogger(__name__)


# Memory types whose values evolve over time and should supersede older versions.
# `event` is append-only (events accumulate). `opinion` is also append-only and
# read by recall as an "arc" — the brief explicitly calls out opinion drift as
# a different shape from a hard correction.
SUPERSEDING_TYPES = {"fact", "preference"}


@dataclass
class ExtractionResult:
    new_memories: list[Memory]
    superseded: list[str]


class Extractor:
    def __init__(self, store: Store, llm: LLMClient, embedder: Embedder):
        self.store = store
        self.llm = llm
        self.embedder = embedder

    async def extract_and_store(
        self,
        *,
        turn_id: str,
        session_id: str,
        user_id: str | None,
        messages: list[dict],
    ) -> ExtractionResult:
        conversation = self._format_conversation(messages)
        candidates = await self.llm.extract_memories(conversation)
        if not candidates:
            return ExtractionResult(new_memories=[], superseded=[])

        # Embed all candidate values in one batch (the value text is what we'll
        # later match against queries — semantic intent is captured here, not
        # in the raw chat).
        texts = [f"{c.key}: {c.value}" for c in candidates]
        try:
            embeddings = await self.embedder.embed(texts)
        except Exception:
            logger.exception("Embedding candidate memories failed; storing without vectors")
            embeddings = [None] * len(candidates)  # type: ignore[list-item]

        new_memories: list[Memory] = []
        superseded: list[str] = []

        # One atomic find->decide->act per candidate. The decide logic lives
        # inside `Store.upsert_memory_atomic` so two concurrent writes for
        # the same (user_id, key) can't both pick the "insert" branch off
        # stale reads (closed both inner and outer race windows — see
        # CHANGELOG v8 and tests/test_supersession_race.py).
        for cand, emb in zip(candidates, embeddings):
            new_mem, superseded_id, _decision = self.store.upsert_memory_atomic(
                user_id=user_id,
                session_id=session_id,
                type_=cand.type,
                key=cand.key,
                value=cand.value,
                confidence=cand.confidence,
                source_session=session_id,
                source_turn=turn_id,
                embedding=emb,
                is_superseding_type=cand.type in SUPERSEDING_TYPES,
                is_correction_hint=cand.supersedes_hint,
            )
            if new_mem is not None:
                new_memories.append(new_mem)
            if superseded_id is not None:
                superseded.append(superseded_id)

        return ExtractionResult(new_memories=new_memories, superseded=superseded)

    @staticmethod
    def _format_conversation(messages: list[dict]) -> str:
        lines = []
        for m in messages:
            role = m.get("role", "user")
            name = m.get("name")
            tag = role if not name else f"{role}:{name}"
            lines.append(f"[{tag}] {m.get('content', '')}")
        return "\n".join(lines)
