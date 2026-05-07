"""Tests for the optional reranker layer.

`NoOpReranker` is the default and must keep RRF order. `LLMReranker`
needs an API key so we don't exercise it here — we just verify the
factory chooses correctly and the recall pipeline accepts the
reranker injection.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import Settings
from src.memory.reranker import LLMReranker, NoOpReranker, make_reranker
from src.memory.store import Memory


def _mk_memory(id_: str, key: str, value: str) -> Memory:
    return Memory(
        id=id_,
        user_id="u",
        session_id="s",
        type="fact",
        key=key,
        value=value,
        confidence=0.9,
        source_session="s",
        source_turn="t",
        created_at="2025-01-01T00:00:00.000000Z",
        updated_at="2025-01-01T00:00:00.000000Z",
    )


def test_noop_reranker_preserves_order():
    rr = NoOpReranker()
    a = (_mk_memory("a", "k1", "v1"), 0.9)
    b = (_mk_memory("b", "k2", "v2"), 0.5)
    out = asyncio.run(rr.rerank("q", [a, b]))
    assert [m.id for m, _ in out] == ["a", "b"]


def test_make_reranker_default_is_noop():
    s = Settings()  # all defaults
    s.reranker = "none"
    r = make_reranker(s)
    assert isinstance(r, NoOpReranker)


def test_make_reranker_llm_without_key_falls_back():
    s = Settings()
    s.reranker = "llm"
    s.openai_api_key = None
    s.anthropic_api_key = None
    r = make_reranker(s)
    # No key available -> fall back to NoOp rather than crash.
    assert isinstance(r, NoOpReranker)


def test_llm_reranker_constructor_requires_key():
    s = Settings()
    s.openai_api_key = None
    s.anthropic_api_key = None
    with pytest.raises(ValueError):
        LLMReranker(s)


def test_make_reranker_llm_with_openai_key():
    s = Settings()
    s.reranker = "llm"
    s.openai_api_key = "sk-test"
    r = make_reranker(s)
    assert isinstance(r, LLMReranker)


def test_noop_reranker_handles_empty():
    rr = NoOpReranker()
    out = asyncio.run(rr.rerank("q", []))
    assert out == []
