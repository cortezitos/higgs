"""Tests for the post-extraction key + value normalisation guards.

These exist to lock in the fixes for review v5's two findings:

  * Bug A — subject confusion (third-party value masquerading as a user
    fact, e.g. `location.current = "sister lives in NYC"`).
  * Bug B — key fragmentation (LLM uses `employment.start`/`.title` for
    what should be `employment.current`, defeating supersession).

If these tests start failing, the live extractor is back to producing
either of those bug shapes.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.memory.key_normalization import (
    canonicalize_key,
    value_is_third_party,
)


# ----- canonicalize_key ----------------------------------------------------


def test_employment_synonyms_collapse_to_current():
    # Bug B: any of these should become employment.current so supersession
    # fires on the next "I work at X" turn.
    for raw in [
        "employment.start",
        "employment.starting",
        "employment.new",
        "employment.next",
        "job",
        "job.start",
        "job.new",
        "career",
        "company",
        "company.current",
        "employer",
        "position",
        "role",
        "occupation",
    ]:
        assert canonicalize_key(raw) == "employment.current", raw


def test_employment_current_passes_through():
    assert canonicalize_key("employment.current") == "employment.current"


def test_employment_title_kept_as_distinct_key():
    # Title is its own logical fact (different from employer).
    assert canonicalize_key("employment.title") == "employment.title"


def test_location_synonyms():
    for raw in ["location", "city", "city.current", "residence", "lives_in", "based_in"]:
        assert canonicalize_key(raw) == "location.current", raw


def test_unknown_top_level_dropped():
    # LLM-invented top-levels outside the closed vocabulary are rejected.
    assert canonicalize_key("career_level") is None
    assert canonicalize_key("netflix.shows.watching") is None
    assert canonicalize_key("favorite") is None


def test_allowed_top_levels_with_freeform_subkey_pass():
    # Subkeys can be free-form once the top-level is approved.
    assert canonicalize_key("opinion.typescript_generics") == "opinion.typescript_generics"
    assert canonicalize_key("allergy.shellfish") == "allergy.shellfish"
    assert canonicalize_key("hobby.bouldering") == "hobby.bouldering"
    assert canonicalize_key("family.partner.name") == "family.partner.name"
    assert canonicalize_key("pet.dog.name") == "pet.dog.name"


def test_empty_or_whitespace_returns_none():
    assert canonicalize_key("") is None
    assert canonicalize_key("   ") is None
    assert canonicalize_key("...") is None


def test_case_and_punctuation_normalisation():
    assert canonicalize_key("Employment.Current") == "employment.current"
    assert canonicalize_key("EMPLOYMENT-CURRENT") == "employment.current"
    assert canonicalize_key("employment current") == "employment.current"


# ----- value_is_third_party ------------------------------------------------


def test_sister_lives_rejected_for_location():
    assert value_is_third_party("sister lives in NYC", "location.current") is True


def test_brother_works_rejected_for_employment():
    assert value_is_third_party("brother works at Goldman", "employment.current") is True


def test_my_sister_form_rejected():
    assert value_is_third_party("my sister Maya lives in NYC", "location.current") is True


def test_his_wife_form_rejected():
    assert value_is_third_party("his wife teaches yoga", "preference.communication") is True


def test_user_self_facts_pass():
    assert value_is_third_party("works at Stripe", "employment.current") is False
    assert value_is_third_party("lives in Berlin", "location.current") is False
    assert value_is_third_party("vegetarian", "diet") is False
    assert value_is_third_party("loves Python", "opinion.python") is False


def test_family_keys_allow_third_party_values():
    # `family.sister.name = "Maya"` is the WHOLE POINT of the family key.
    assert value_is_third_party("Maya", "family.sister.name") is False
    # Even more verbose family values should pass.
    assert value_is_third_party("sister named Maya", "family.sister.name") is False


def test_pronoun_starts_rejected():
    assert value_is_third_party("they live in Tokyo", "location.current") is True
    assert value_is_third_party("she works at Google", "employment.current") is True


def test_empty_value_passes():
    assert value_is_third_party("", "location.current") is False
