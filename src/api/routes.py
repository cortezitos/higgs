from __future__ import annotations

import hmac
import logging
from typing import Annotated

from fastapi import APIRouter, Header, HTTPException, Request, Response, status

from ..memory.store import Store
from .schemas import (
    Citation,
    MemoriesResponse,
    MemoryRecord,
    RecallRequest,
    RecallResponse,
    SearchRequest,
    SearchResponse,
    SearchResult,
    TurnRequest,
    TurnResponse,
)

logger = logging.getLogger(__name__)
router = APIRouter()


def _check_auth(request: Request, authorization: str | None) -> None:
    settings = request.app.state.settings
    expected = settings.auth_token
    if not expected:
        return
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="missing bearer token")
    token = authorization.split(" ", 1)[1].strip()
    # Constant-time comparison to defeat token-length / prefix timing attacks.
    if not hmac.compare_digest(token, expected):
        raise HTTPException(status_code=401, detail="invalid bearer token")


@router.get("/health")
async def health(request: Request) -> dict:
    """Liveness AND readiness — DB ping plus extension liveness."""
    store: Store = request.app.state.store
    try:
        store.healthcheck()
    except Exception as e:
        logger.exception("health check failed")
        raise HTTPException(status_code=503, detail=str(e))
    return {"status": "ok"}


@router.post("/turns", status_code=status.HTTP_201_CREATED, response_model=TurnResponse)
async def post_turn(
    body: TurnRequest,
    request: Request,
    authorization: Annotated[str | None, Header()] = None,
) -> TurnResponse:
    _check_auth(request, authorization)
    store: Store = request.app.state.store
    extractor = request.app.state.extractor
    embedder = request.app.state.embedder

    raw = body.model_dump()
    messages = [m.model_dump() for m in body.messages]

    # Embed messages so they can power /search and the recall fallback.
    try:
        message_embeddings = await embedder.embed([m["content"] for m in messages])
    except Exception:
        logger.exception("embedding messages failed; persisting without vectors")
        message_embeddings = None

    turn_id = store.insert_turn(
        session_id=body.session_id,
        user_id=body.user_id,
        timestamp=body.timestamp,
        metadata=body.metadata,
        raw=raw,
        messages=messages,
        message_embeddings=message_embeddings,
    )

    # Synchronous extraction — the brief explicitly says: "take as long as
    # you need ... don't waste time on async orchestration". After this
    # returns, /recall and /memories must immediately reflect the writes.
    try:
        await extractor.extract_and_store(
            turn_id=turn_id,
            session_id=body.session_id,
            user_id=body.user_id,
            messages=messages,
        )
    except Exception:
        logger.exception("extraction failed for turn %s; turn persisted, memories empty", turn_id)
        # Still return 201: raw turn persisted, can be re-extracted later.

    return TurnResponse(id=turn_id)


@router.post("/recall", response_model=RecallResponse)
async def post_recall(
    body: RecallRequest,
    request: Request,
    authorization: Annotated[str | None, Header()] = None,
) -> RecallResponse:
    _check_auth(request, authorization)
    recaller = request.app.state.recaller

    result = await recaller.recall(
        query=body.query,
        session_id=body.session_id,
        user_id=body.user_id,
        max_tokens=body.max_tokens,
    )
    return RecallResponse(
        context=result.context,
        citations=[
            Citation(turn_id=c.turn_id, score=c.score, snippet=c.snippet)
            for c in result.citations
        ],
    )


@router.post("/search", response_model=SearchResponse)
async def post_search(
    body: SearchRequest,
    request: Request,
    authorization: Annotated[str | None, Header()] = None,
) -> SearchResponse:
    """Structured-results sibling of /recall.

    Uses the same hybrid pipeline (BM25 + vec + RRF + reranker) so a
    consumer that prefers structured rows gets the same ranking quality
    as a consumer that takes the prose context.
    """
    _check_auth(request, authorization)
    store: Store = request.app.state.store
    embedder = request.app.state.embedder
    reranker = request.app.state.reranker

    bm25_hits = store.fts_search_memories(
        body.query, body.user_id, limit=body.limit * 2, session_id=body.session_id
    )
    vector_hits: list[tuple[str, float]] = []
    try:
        q_emb = (await embedder.embed([body.query]))[0]
        vector_hits = store.vec_search_memories(
            q_emb, body.user_id, limit=body.limit * 2, session_id=body.session_id
        )
    except Exception:
        logger.exception("vector search failed during /search")

    # RRF fuse
    scores: dict[str, float] = {}
    for results in (bm25_hits, vector_hits):
        for rank, (mid, _) in enumerate(results, start=1):
            scores[mid] = scores.get(mid, 0.0) + 1.0 / (60 + rank)

    # Batch fetch + filter to active and session_id (when supplied)
    by_id = store.get_memories_by_ids(list(scores.keys()))
    candidates: list[tuple] = []
    for mid, score in scores.items():
        m = by_id.get(mid)
        if m is None or not m.active:
            continue
        if body.session_id and m.session_id != body.session_id:
            continue
        candidates.append((m, score))

    candidates.sort(key=lambda t: t[1], reverse=True)

    # Apply the optional reranker (NoOp by default)
    try:
        candidates = await reranker.rerank(body.query, candidates, top_k=body.limit)
    except Exception:
        logger.exception("rerank failed during /search; using RRF order")

    out: list[SearchResult] = []
    for m, score in candidates[: body.limit]:
        out.append(
            SearchResult(
                content=f"{m.key}: {m.value}",
                score=float(score),
                session_id=m.session_id,
                timestamp=m.created_at,
                metadata={
                    "type": m.type,
                    "key": m.key,
                    "value": m.value,
                    "confidence": m.confidence,
                    "source_turn": m.source_turn,
                    "supersedes": m.supersedes,
                },
            )
        )
    return SearchResponse(results=out)


@router.get("/users/{user_id}/memories", response_model=MemoriesResponse)
async def get_user_memories(
    user_id: str,
    request: Request,
    authorization: Annotated[str | None, Header()] = None,
) -> MemoriesResponse:
    _check_auth(request, authorization)
    store: Store = request.app.state.store
    # Path param can't be NULL — always treat as a real user_id, not the
    # anonymous bucket. (The anonymous bucket is per-session and isn't
    # exposed via this endpoint.)
    rows = store.get_memories_for_user(user_id)
    return MemoriesResponse(
        memories=[
            MemoryRecord(
                id=m.id,
                type=m.type,  # type: ignore[arg-type]
                key=m.key,
                value=m.value,
                confidence=m.confidence,
                source_session=m.source_session,
                source_turn=m.source_turn,
                created_at=m.created_at,
                updated_at=m.updated_at,
                supersedes=m.supersedes,
                active=m.active,
            )
            for m in rows
        ]
    )


@router.delete("/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_session(
    session_id: str,
    request: Request,
    authorization: Annotated[str | None, Header()] = None,
) -> Response:
    _check_auth(request, authorization)
    store: Store = request.app.state.store
    store.delete_session(session_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.delete("/users/{user_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_user(
    user_id: str,
    request: Request,
    authorization: Annotated[str | None, Header()] = None,
) -> Response:
    _check_auth(request, authorization)
    store: Store = request.app.state.store
    store.delete_user(user_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/admin/stats")
async def admin_stats(
    request: Request,
    authorization: Annotated[str | None, Header()] = None,
) -> dict:
    """Lightweight visibility — counts, settings provider info."""
    _check_auth(request, authorization)
    store: Store = request.app.state.store
    settings = request.app.state.settings
    counts = store.counts()
    return {
        **counts,
        "llm_provider": settings.llm_provider,
        "embedding_provider": settings.embedding_provider,
        "embedding_dim": settings.embedding_dim,
        "reranker": settings.reranker,
    }
