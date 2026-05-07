from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from ..config import Settings
from .embedder import Embedder
from .reranker import Reranker
from .store import Memory, Store

logger = logging.getLogger(__name__)


@dataclass
class RecallCitation:
    turn_id: str
    score: float
    snippet: str


@dataclass
class RecallResult:
    context: str
    citations: list[RecallCitation]


# Type priorities used both for boosting and for context-section ordering.
# Stable facts come first because the brief says "stable user facts first"
# when budget is tight. Preferences are next because they're durable. Opinions
# and events are episodic — included only when query-relevant.
TYPE_PRIORITY: dict[str, int] = {
    "fact": 0,
    "preference": 1,
    "opinion": 2,
    "event": 3,
}


# Recent-context section (verbatim message snippets) is bounded to roughly
# 1/4 of the recent budget so the relevance section gets the rest. Tuned
# alongside `Settings.budget_recent`.
RECENT_RELEVANT_LIMIT = 4


class Recaller:
    def __init__(
        self,
        store: Store,
        embedder: Embedder,
        settings: Settings,
        reranker: Reranker | None = None,
    ):
        self.store = store
        self.embedder = embedder
        self.settings = settings
        self.reranker = reranker

    async def recall(
        self,
        *,
        query: str,
        session_id: str,
        user_id: str | None,
        max_tokens: int,
    ) -> RecallResult:
        # 1. Hybrid retrieval over memories ----------------------------------
        bm25_hits = self.store.fts_search_memories(
            query,
            user_id=user_id,
            limit=self.settings.bm25_top_k,
            session_id=session_id,
        )

        vector_hits: list[tuple[str, float]] = []
        try:
            q_emb = (await self.embedder.embed([query]))[0]
            vector_hits = self.store.vec_search_memories(
                q_emb,
                user_id=user_id,
                limit=self.settings.vector_top_k,
                session_id=session_id,
            )
        except Exception:
            logger.exception("Vector search failed; using BM25 only")

        fused = self._rrf_fuse([bm25_hits, vector_hits], k=self.settings.rrf_k)

        # 2. Multi-hop entity expansion -------------------------------------
        # Pull entities from the query and re-search to bridge memories that
        # don't co-occur in a single document. E.g. "city of user with dog
        # Biscuit" needs both pet.dog.name=Biscuit and location.current=...
        # to be retrieved.
        ENTITY_BIAS = 0.25  # roughly equivalent to one extra retrieval at rank 3
        for entity in _extract_entities(query):
            extra = self.store.fts_search_memories(
                entity, user_id=user_id, limit=10, session_id=session_id
            )
            for mid, _score in extra:
                fused[mid] = fused.get(mid, 0.0) + ENTITY_BIAS

        # 3. Type-aware boost — single batched lookup instead of N round-trips.
        memories_by_id = self.store.get_memories_by_ids(list(fused.keys()))
        for mid in list(fused.keys()):
            mem = memories_by_id.get(mid)
            if mem is None or not mem.active:
                fused.pop(mid, None)
                memories_by_id.pop(mid, None)
                continue
            fused[mid] += _type_boost(mem.type)

        ranked_query_relevant: list[tuple[Memory, float]] = sorted(
            ((memories_by_id[mid], score) for mid, score in fused.items()),
            key=lambda t: t[1],
            reverse=True,
        )

        # 3b. Optional rerank pass over the top-K. Default `NoOpReranker`
        # passes through; `LLMReranker` rescores the head with the LLM.
        if self.reranker is not None and ranked_query_relevant:
            try:
                ranked_query_relevant = await self.reranker.rerank(
                    query, ranked_query_relevant, top_k=self.settings.rerank_top_k
                )
            except Exception:
                logger.exception("Reranker failed; using RRF order")

        # 4. Always include the user's stable profile (facts + preferences).
        # This is the "primary signal" the brief calls out: stable user facts
        # come first when budget is tight and underpin multi-hop questions.
        all_user_memories = self.store.get_memories_for_user(
            user_id, session_id=session_id
        )
        stable_profile: list[Memory] = sorted(
            (m for m in all_user_memories if m.active and m.type in ("fact", "preference")),
            key=lambda m: (TYPE_PRIORITY[m.type], -m.confidence, m.created_at),
        )

        # 5a. Relevant recent message snippets — uses messages_fts/vec
        # (previously dead retrieval surface). For queries that are about
        # something said earlier this session in plain prose, BM25 on the
        # message text gives lift that the memory-table doesn't.
        recent_relevant: list[tuple[str, str, float, str]] = []
        try:
            msg_bm25 = self.store.fts_search_messages(
                query, user_id=user_id, session_id=session_id,
                limit=RECENT_RELEVANT_LIMIT,
            )
            for mid, turn_id, score, content, _sess in msg_bm25:
                recent_relevant.append((mid, turn_id, score, content))
        except Exception:
            logger.exception("recent-relevant message FTS failed; skipping")

        # 5b. Pure-chronological tail of the current session (always
        # included even if 5a already surfaced overlap — they represent
        # different things: 5a = "messages relevant to this query", 5b =
        # "what was just said").
        recent_msgs = self.store.get_recent_messages(session_id, limit=6)

        # 6. Opinion arcs --------------------------------------------------
        opinion_arcs = self._build_opinion_arcs(all_user_memories)

        # 7. Budget-aware assembly ----------------------------------------
        return self._assemble(
            query=query,
            stable_profile=stable_profile,
            query_relevant=ranked_query_relevant,
            recent_relevant=recent_relevant,
            recent_msgs=recent_msgs,
            opinion_arcs=opinion_arcs,
            max_tokens=max_tokens,
        )

    # ------------------------------------------------------------- internals

    def _rrf_fuse(
        self,
        result_lists: list[list[tuple[str, float]]],
        k: int = 60,
    ) -> dict[str, float]:
        """Reciprocal rank fusion. score(d) = sum_i 1/(k + rank_i(d))."""
        scores: dict[str, float] = {}
        for results in result_lists:
            for rank, (doc_id, _) in enumerate(results, start=1):
                scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
        return scores

    def _build_opinion_arcs(
        self, memories: list[Memory]
    ) -> dict[str, list[Memory]]:
        arcs: dict[str, list[Memory]] = {}
        for m in memories:
            if m.type != "opinion":
                continue
            arcs.setdefault(m.key, []).append(m)
        for key, items in arcs.items():
            items.sort(key=lambda m: m.created_at)
        return arcs

    def _assemble(
        self,
        *,
        query: str,
        stable_profile: list[Memory],
        query_relevant: list[tuple[Memory, float]],
        recent_relevant: list[tuple[str, str, float, str]],
        recent_msgs: list[tuple[str, str, str, str]],
        opinion_arcs: dict[str, list[Memory]],
        max_tokens: int,
    ) -> RecallResult:
        # Token budget: char/4 estimate; cap each section. Brief allows up to 2x.
        char_budget = max_tokens * 4

        budget_facts = int(char_budget * self.settings.budget_facts)
        budget_query = int(char_budget * self.settings.budget_query)
        budget_recent = int(char_budget * self.settings.budget_recent)

        sections: list[str] = []
        # We collect citations into per-section lists, sort by score
        # within each section, and concatenate at the end so the citation
        # ordering matches a consumer's intuition (highest-confidence
        # facts first, then highest-scoring query-relevant hits).
        profile_citations: list[RecallCitation] = []
        query_citations: list[RecallCitation] = []
        used_chars = 0
        emitted_ids: set[str] = set()

        # --- Section 1: stable user facts ---------------------------------
        if stable_profile and budget_facts > 0:
            section_lines = ["## Known facts about this user"]
            for m in stable_profile:
                line = f"- {m.value}"
                if m.type == "preference":
                    line = f"- (preference) {m.value}"
                if used_chars + len(line) > budget_facts:
                    break
                section_lines.append(line)
                used_chars += len(line)
                emitted_ids.add(m.id)
                profile_citations.append(
                    RecallCitation(
                        turn_id=m.source_turn,
                        score=m.confidence,
                        snippet=f"{m.key}: {m.value}",
                    )
                )
            if len(section_lines) > 1:
                sections.append("\n".join(section_lines))

        # --- Section 2: query-relevant memories ---------------------------
        if query_relevant and budget_query > 0:
            section_lines = ["## Relevant from prior conversations"]
            local_used = 0
            for mem, score in query_relevant:
                if mem.id in emitted_ids:
                    continue
                if mem.type in ("fact", "preference"):
                    continue
                date = mem.created_at[:10]
                line = f"- [{date}] {mem.value}"
                if local_used + len(line) > budget_query:
                    break
                section_lines.append(line)
                local_used += len(line)
                emitted_ids.add(mem.id)
                query_citations.append(
                    RecallCitation(
                        turn_id=mem.source_turn,
                        score=float(score),
                        snippet=f"{mem.key}: {mem.value}",
                    )
                )
            arc_keys = {m.key for m, _ in query_relevant if m.type == "opinion"}
            for key in arc_keys:
                arc = opinion_arcs.get(key, [])
                if len(arc) <= 1:
                    continue
                arc_line = "- (opinion arc) " + " -> ".join(
                    f"{m.created_at[:10]}: {m.value}" for m in arc
                )
                if local_used + len(arc_line) > budget_query:
                    continue
                section_lines.append(arc_line)
                local_used += len(arc_line)
            if len(section_lines) > 1:
                sections.append("\n".join(section_lines))

        # --- Section 3a: query-relevant message snippets ------------------
        # Splits the recent-context budget 50/50 between BM25-relevant
        # snippets and the pure chronological tail.
        budget_recent_relevant = budget_recent // 2
        budget_recent_chrono = budget_recent - budget_recent_relevant
        if recent_relevant and budget_recent_relevant > 0:
            section_lines = ["## Relevant message snippets from this session"]
            local_used = 0
            for _msg_id, turn_id, score, content in recent_relevant:
                snippet = content.replace("\n", " ").strip()
                if len(snippet) > 200:
                    snippet = snippet[:197] + "..."
                line = f"- {snippet}"
                if local_used + len(line) > budget_recent_relevant:
                    break
                section_lines.append(line)
                local_used += len(line)
                query_citations.append(
                    RecallCitation(
                        turn_id=turn_id,
                        score=float(score),
                        snippet=snippet[:120],
                    )
                )
            if len(section_lines) > 1:
                sections.append("\n".join(section_lines))

        # --- Section 3b: chronological recent context ---------------------
        if recent_msgs and budget_recent_chrono > 0:
            section_lines = ["## Recent context from this session"]
            local_used = 0
            for _, turn_id, role, content in recent_msgs:
                snippet = content.replace("\n", " ").strip()
                if len(snippet) > 200:
                    snippet = snippet[:197] + "..."
                line = f"- [{role}] {snippet}"
                if local_used + len(line) > budget_recent_chrono:
                    break
                section_lines.append(line)
                local_used += len(line)
            if len(section_lines) > 1:
                sections.append("\n".join(section_lines))

        context = "\n\n".join(sections)
        # Hard truncate at 2x budget (brief's tolerance)
        max_chars = max_tokens * 4 * 2
        if len(context) > max_chars:
            context = context[:max_chars]

        # Sort each section's citations by score DESC (within-section), then
        # concatenate. The ordering is now: highest-confidence stable facts,
        # then highest-scoring query-relevant hits. The README "Citations"
        # subsection documents that scores are not comparable across sections.
        profile_citations.sort(key=lambda c: c.score, reverse=True)
        query_citations.sort(key=lambda c: c.score, reverse=True)
        citations = profile_citations + query_citations

        return RecallResult(context=context, citations=citations)


def _type_boost(type_: str) -> float:
    return {
        "fact": 0.05,
        "preference": 0.03,
        "opinion": 0.0,
        "event": 0.0,
    }.get(type_, 0.0)


# Match capitalised tokens of length >=2. We used to require >=3 to filter
# pronouns ("Hi", "We"), but that excluded common short proper nouns like
# "SF", "NYC", "JP", "AI". Two-letter all-caps acronyms (NY, LA, UK) are now
# included; the stop-list catches the false positives.
_PROPER_NAME = re.compile(r"\b[A-Z][a-zA-Z]{1,}\b")

# Words that are capitalized at sentence start but aren't entities. Used as
# a stop-list so we can include the FIRST token of the query when it's a real
# proper noun (e.g. "Notion is the company"), not just skip it blindly.
_QUERY_STOP_WORDS = {
    "What", "Where", "Who", "Whose", "Whom", "How", "Why", "When", "Which",
    "Does", "Did", "Do", "Is", "Are", "Was", "Were", "Will", "Would",
    "Can", "Could", "Should", "May", "Might", "Has", "Have", "Had",
    "The", "This", "That", "These", "Those", "Any", "All", "Some", "Such",
    "Tell", "Show", "List", "Find", "Give", "Let", "Please",
    "Yes", "No",
    # 2-letter capitalised tokens that aren't entities. Real 2-letter
    # proper nouns (SF, NY, LA, UK, AI, ML, JP) ride through.
    "If", "Or", "It", "On", "In", "At", "Of", "To", "By", "Be", "We", "He",
    "Hi", "Yo", "OK", "Ok", "Oh", "Up", "Us", "Me", "My", "An", "Am",
    "So", "As", "Re",
}


def _extract_entities(query: str) -> list[str]:
    """Find proper-noun-like tokens for multi-hop expansion.

    Includes the first token (so "Notion is hiring" finds Notion) but skips
    common interrogative / determiner / verb words that are routinely
    capitalized at sentence start. Order-preserving dedup, capped at 5.
    """
    candidates = _PROPER_NAME.findall(query)
    seen: dict[str, None] = {}
    for c in candidates:
        if c in _QUERY_STOP_WORDS:
            continue
        seen[c] = None
        if len(seen) >= 5:
            break
    return list(seen.keys())
