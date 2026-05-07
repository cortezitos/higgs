"""Tests for the multi-hop entity extractor in recall.py.

The previous implementation skipped the first query token blindly, dropping
real entities like "Notion" in "Notion is hiring". The new version uses a
stop-list of interrogatives/articles so genuine proper nouns at sentence
start ride through.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.memory.recall import _extract_entities


def test_entity_at_first_position_is_kept():
    # Regression: previously "Notion" would be skipped because it's word #1.
    assert "Notion" in _extract_entities("Notion is hiring")


def test_first_token_interrogative_dropped():
    # "What" / "Where" etc. shouldn't appear as entities even though they're
    # capitalized.
    out = _extract_entities("What city does the user live in?")
    assert "What" not in out
    assert "City" not in out  # not capitalized in input -> never matched


def test_proper_nouns_after_interrogative_kept():
    out = _extract_entities("Where does Maya work?")
    assert "Maya" in out
    assert "Where" not in out


def test_dedup_preserves_order():
    out = _extract_entities("Maya works at Stripe. Maya likes Stripe.")
    assert out == ["Maya", "Stripe"]


def test_short_capitalized_tokens_ignored():
    # _PROPER_NAME requires 3+ chars; "Hi" / "Yo" are filtered.
    out = _extract_entities("Hi! Maya is here.")
    assert "Hi" not in out
    assert "Maya" in out


def test_caps_query_with_no_real_entities():
    out = _extract_entities("Where do they live?")
    assert out == []


def test_cap_at_5_entities():
    out = _extract_entities(
        "Maya, Stripe, Notion, Berlin, Tokyo, Amsterdam, Sydney, Lisbon are all words"
    )
    assert len(out) == 5
