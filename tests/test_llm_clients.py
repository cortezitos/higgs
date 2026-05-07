"""Mocked-HTTP tests for the LLM clients.

Locks down the request shape (model, response_format, system prompt) and
the response parse so a silent OpenAI/Anthropic API change can't slip
through unnoticed.
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import Settings
from src.memory.llm import (
    AnthropicLLM,
    OpenAILLM,
    _parse_extraction_json,
)
from src.memory.reranker import LLMReranker


# ---------- OpenAI client -----------------------------------------------


def _openai_settings() -> Settings:
    s = Settings()
    s.openai_api_key = "sk-test"
    s.extraction_model = "gpt-4o-mini"
    return s


def test_openai_extract_request_shape_and_parse(monkeypatch):
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content)
        body = {
            "choices": [{
                "message": {
                    "content": json.dumps({
                        "memories": [
                            {"type": "fact", "key": "employment.current",
                             "value": "works at Stripe", "confidence": 0.95},
                        ]
                    })
                }
            }]
        }
        return httpx.Response(200, json=body)

    transport = httpx.MockTransport(handler)
    client = OpenAILLM(_openai_settings())
    client._client = httpx.AsyncClient(transport=transport)

    result = asyncio.run(client.extract_memories("[user] I work at Stripe."))

    assert "/chat/completions" in captured["url"]
    assert captured["headers"]["authorization"] == "Bearer sk-test"
    assert captured["body"]["model"] == "gpt-4o-mini"
    assert captured["body"]["response_format"] == {"type": "json_object"}
    assert captured["body"]["messages"][0]["role"] == "system"
    assert captured["body"]["messages"][1]["role"] == "user"
    # v9: temperature removed (gpt-5* rejects it); max_completion_tokens added.
    assert "temperature" not in captured["body"]
    assert captured["body"]["max_completion_tokens"] >= 256

    assert len(result) == 1
    assert result[0].type == "fact"
    assert result[0].key == "employment.current"
    assert result[0].value == "works at Stripe"

    asyncio.run(client.aclose())


def test_openai_falls_back_to_rule_based_on_5xx(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="Service Unavailable")

    client = OpenAILLM(_openai_settings())
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    # The conversation contains a rule-extractable fact, so the fallback
    # path can prove it ran by returning at least one memory.
    result = asyncio.run(client.extract_memories("[user] I work at Stripe."))
    assert any("Stripe" in m.value for m in result), (
        "OpenAI 5xx should fall back to rule-based extraction, not raise"
    )

    asyncio.run(client.aclose())


def test_openai_falls_back_on_malformed_json(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "this is not json at all"}}]
        })

    client = OpenAILLM(_openai_settings())
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    result = asyncio.run(client.extract_memories("[user] hello"))
    # Malformed JSON parses to no memories; we don't raise.
    assert result == []
    asyncio.run(client.aclose())


# ---------- Anthropic client --------------------------------------------


def _anthropic_settings() -> Settings:
    s = Settings()
    s.anthropic_api_key = "sk-ant-test"
    s.extraction_model_anthropic = "claude-haiku-4-5-20251001"
    return s


def test_anthropic_extract_request_shape_and_parse():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json={
            "content": [{
                "type": "text",
                "text": json.dumps({"memories": [
                    {"type": "fact", "key": "diet", "value": "vegetarian",
                     "confidence": 0.95}
                ]}),
            }]
        })

    client = AnthropicLLM(_anthropic_settings())
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    result = asyncio.run(client.extract_memories("[user] I'm vegetarian."))
    assert "/messages" in captured["url"]
    assert captured["headers"]["x-api-key"] == "sk-ant-test"
    assert captured["headers"]["anthropic-version"] == "2023-06-01"
    assert captured["body"]["model"] == "claude-haiku-4-5-20251001"
    assert captured["body"]["max_tokens"] > 0
    assert captured["body"]["messages"][0]["role"] == "user"
    assert "system" in captured["body"]
    assert result[0].value == "vegetarian"
    asyncio.run(client.aclose())


# ---------- _parse_extraction_json matrix -------------------------------


# Note: keys below use canonical forms (`diet`, `employment.current`, …)
# because v9 added a post-extraction `canonicalize_key` filter that drops
# memories with non-canonical top-level keys. See
# tests/test_key_normalization.py for the normalisation test matrix.

def test_parse_clean_json():
    out = _parse_extraction_json(
        '{"memories": [{"type":"fact","key":"diet","value":"vegetarian","confidence":0.9}]}'
    )
    assert len(out) == 1
    assert out[0].key == "diet" and out[0].value == "vegetarian"


def test_parse_strips_code_fences():
    out = _parse_extraction_json(
        "```json\n"
        '{"memories":[{"type":"fact","key":"diet","value":"vegan","confidence":0.5}]}'
        "\n```"
    )
    assert len(out) == 1


def test_parse_finds_embedded_object_amid_prose():
    text = (
        "Here's the extraction:\n"
        '{"memories":[{"type":"fact","key":"location.current","value":"Berlin","confidence":0.9}]}\n'
        "Hope that helps."
    )
    out = _parse_extraction_json(text)
    assert len(out) == 1
    assert out[0].value == "Berlin"


def test_parse_invalid_type_falls_back_to_fact():
    out = _parse_extraction_json(
        '{"memories":[{"type":"random","key":"diet","value":"vegan","confidence":0.5}]}'
    )
    assert out[0].type == "fact"


def test_parse_clamps_out_of_range_confidence():
    out = _parse_extraction_json(
        '{"memories":[{"type":"fact","key":"diet","value":"vegan","confidence":2.5}]}'
    )
    assert out[0].confidence == 1.0
    out = _parse_extraction_json(
        '{"memories":[{"type":"fact","key":"diet","value":"vegan","confidence":-2}]}'
    )
    assert out[0].confidence == 0.0


def test_parse_skips_entries_missing_key_or_value():
    out = _parse_extraction_json(
        '{"memories":[{"type":"fact","key":"","value":"v","confidence":0.5},'
        '{"type":"fact","key":"diet","value":"","confidence":0.5}]}'
    )
    assert out == []


def test_parse_drops_non_canonical_keys():
    # New in v9: the post-extraction canonicalizer drops keys whose
    # top-level isn't in the closed vocabulary. `netflix.shows` and
    # `favorite_color` aren't in `ALLOWED_TOP_LEVEL_KEYS`.
    out = _parse_extraction_json(
        '{"memories":[{"type":"fact","key":"netflix.shows","value":"v","confidence":0.5},'
        '{"type":"fact","key":"favorite_color","value":"v","confidence":0.5}]}'
    )
    assert out == []


def test_parse_canonicalizes_employment_synonyms():
    # `career` → `employment.current` via the synonym map. This is the
    # core fix for review v5's key-fragmentation bug.
    out = _parse_extraction_json(
        '{"memories":[{"type":"fact","key":"career","value":"works at Stripe","confidence":0.9}]}'
    )
    assert len(out) == 1
    assert out[0].key == "employment.current"


def test_parse_drops_third_party_values():
    # New in v9: subject-attribution filter — values that begin with a
    # third-party-relation noun ("sister lives in NYC") are rejected
    # unless the key itself is `family.*`.
    out = _parse_extraction_json(
        '{"memories":[{"type":"fact","key":"location.current","value":"sister lives in NYC","confidence":0.9}]}'
    )
    assert out == []
    # But `family.sister.name` IS allowed to describe a sister
    out = _parse_extraction_json(
        '{"memories":[{"type":"fact","key":"family.sister.name","value":"Maya","confidence":0.95}]}'
    )
    assert len(out) == 1


def test_parse_skips_non_dict_entries():
    out = _parse_extraction_json(
        '{"memories":["just a string", null, '
        '{"type":"fact","key":"diet","value":"vegan","confidence":0.9}]}'
    )
    assert len(out) == 1


def test_parse_handles_correction_flag():
    out = _parse_extraction_json(
        '{"memories":[{"type":"fact","key":"employment.current","value":"works at X","confidence":0.9,"is_correction":true}]}'
    )
    assert out[0].supersedes_hint is True


def test_parse_empty_string_returns_empty_list():
    assert _parse_extraction_json("") == []


def test_parse_garbage_returns_empty_list():
    assert _parse_extraction_json("totally not json {{{") == []


def test_parse_missing_memories_field():
    assert _parse_extraction_json('{"oops": []}') == []


# ---------- LLMReranker score parse -------------------------------------


def test_llm_reranker_parses_scores():
    s = _openai_settings()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={
            "choices": [{
                "message": {
                    "content": json.dumps({"scores": [
                        {"index": 0, "score": 0.1},
                        {"index": 1, "score": 0.9},
                    ]})
                }
            }]
        })

    rr = LLMReranker(s)
    rr._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    from src.memory.store import Memory
    a = Memory(id="a", user_id="u", session_id="s", type="fact", key="k",
               value="v1", confidence=0.9, source_session="s", source_turn="t",
               created_at="2025", updated_at="2025")
    b = Memory(id="b", user_id="u", session_id="s", type="fact", key="k",
               value="v2", confidence=0.9, source_session="s", source_turn="t",
               created_at="2025", updated_at="2025")

    out = asyncio.run(rr.rerank("q", [(a, 0.5), (b, 0.4)]))
    # b should rank above a after rerank because LLM gave it 0.9 vs 0.1
    assert out[0][0].id == "b"
    asyncio.run(rr.aclose())


def test_llm_reranker_falls_back_on_5xx():
    s = _openai_settings()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500)

    rr = LLMReranker(s)
    rr._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    from src.memory.store import Memory
    a = Memory(id="a", user_id="u", session_id="s", type="fact", key="k",
               value="v1", confidence=0.9, source_session="s", source_turn="t",
               created_at="2025", updated_at="2025")
    b = Memory(id="b", user_id="u", session_id="s", type="fact", key="k",
               value="v2", confidence=0.9, source_session="s", source_turn="t",
               created_at="2025", updated_at="2025")

    # On 5xx the reranker returns the input unchanged.
    out = asyncio.run(rr.rerank("q", [(a, 0.5), (b, 0.4)]))
    assert [m.id for m, _ in out] == ["a", "b"]
    asyncio.run(rr.aclose())
