"""Key + value normalisation for extracted memories.

Two bugs found in the live-LLM bench (review v5):

1. **Key fragmentation** — the LLM is free to invent keys, so
   "I work at Stripe" -> `employment.current` and "starting at Notion
   next Monday" -> `employment.start` were stored as DIFFERENT keys.
   Supersession keys on `(user_id, key)`, so neither row superseded the
   other. Both Stripe and Notion stayed active.
   Fix: closed top-level vocabulary + a synonym map that collapses
   common LLM variants ("employment.start", "job", "work.current") into
   the canonical key ("employment.current") BEFORE the supersession
   atomic upsert sees them.

2. **Subject confusion** — "My sister Maya lives in NYC" produced
   `location.current = "sister lives in NYC"` for the USER. The user's
   actual location was buried as an event.move. Recall returned
   "sister lives in NYC" as the answer to "where does the user live".
   Fix: reject any value that begins with a third-party-relation noun
   ("sister lives ...", "brother works ..."). Family-relation NAMES
   (`family.sister.name = "Maya"`) are still allowed.

These run AFTER LLM extraction and BEFORE the upsert_memory_atomic call,
so the LLM's freedom is bounded but its language understanding is still
used. The system prompt also nudges the LLM toward these constraints —
the post-processing here is the safety net.
"""
from __future__ import annotations

import re

# ----------------------------------------------------------------- key vocab

# The closed set of allowed top-level key prefixes. Anything not on this
# list (e.g. an LLM-invented top-level like "career") is dropped.
ALLOWED_TOP_LEVEL_KEYS = frozenset({
    "employment",         # employment.current, employment.previous, employment.title
    "location",           # location.current, location.previous
    "family",             # family.{relation}.name
    "pet",                # pet.{species}.name, pet.{species}.breed
    "diet",               # leaf — no subkey
    "allergy",            # allergy.<allergen>
    "preference",         # preference.communication, preference.language.coding
    "opinion",            # opinion.<topic>
    "event",              # event.move, event.travel
    "age",                # leaf
    "relationship",       # relationship.status
    "hobby",              # hobby.<activity>
    "project",            # project.current, project.past
    "skills",             # skills.<area>
    "demographics",       # demographics.country, demographics.timezone
})

# Whole-key synonym map applied first. Anything matched here is rewritten
# to the canonical key. Keys here MUST themselves be in the allowed set
# after rewriting.
KEY_SYNONYMS: dict[str, str] = {
    # employment
    "employment": "employment.current",
    "employment.start": "employment.current",
    "employment.starting": "employment.current",
    "employment.new": "employment.current",
    "employment.next": "employment.current",
    "employment.future": "employment.current",
    "employment.upcoming": "employment.current",
    "employment.role": "employment.current",
    "employment.position": "employment.current",
    "employment.job": "employment.current",
    "employment.company": "employment.current",
    "employment.employer": "employment.current",
    "job": "employment.current",
    "job.current": "employment.current",
    "job.new": "employment.current",
    "job.start": "employment.current",
    "work": "employment.current",
    "work.current": "employment.current",
    "career": "employment.current",
    "career.current": "employment.current",
    "company": "employment.current",
    "company.current": "employment.current",
    "company.employer": "employment.current",
    "employer": "employment.current",
    "employer.current": "employment.current",
    "position": "employment.current",
    "position.current": "employment.current",
    "role": "employment.current",
    "role.current": "employment.current",
    "occupation": "employment.current",
    "occupation.current": "employment.current",
    "profession": "employment.current",
    "employment.previous": "employment.previous",
    "employment.former": "employment.previous",
    "employment.past": "employment.previous",
    "job.previous": "employment.previous",
    "job.past": "employment.previous",
    "job.former": "employment.previous",
    "company.previous": "employment.previous",
    "company.former": "employment.previous",
    "company.past": "employment.previous",
    # location
    "location": "location.current",
    "location.city": "location.current",
    "location.country": "location.current",
    "city": "location.current",
    "city.current": "location.current",
    "residence": "location.current",
    "residence.current": "location.current",
    "lives_in": "location.current",
    "lives": "location.current",
    "home_city": "location.current",
    "based_in": "location.current",
    "location.previous": "location.previous",
    "location.former": "location.previous",
    "location.past": "location.previous",
    "city.previous": "location.previous",
    # diet
    "diet.current": "diet",
    "diet.type": "diet",
    "dietary": "diet",
    "dietary_restriction": "diet",
    # age
    "age.current": "age",
    "age.years": "age",
    # relationship
    "marital_status": "relationship.status",
    "marital.status": "relationship.status",
    "relationship_status": "relationship.status",
    # opinion
    "opinions": "opinion",
    "view": "opinion",
    "views": "opinion",
}

# ---------------------------------------------------------- subject filter

# Tokens that, when at the START of a value, indicate the value is about
# a third party rather than the user themselves. Keys whose top-level is
# `family` are exempt (those are *supposed* to describe family members).
_THIRD_PARTY_PREFIXES = frozenset({
    "brother", "sister", "wife", "husband", "partner", "spouse",
    "mom", "dad", "mother", "father", "parents", "parent",
    "son", "daughter", "child", "children", "kid", "kids",
    "friend", "colleague", "boss", "manager", "coworker",
    "boyfriend", "girlfriend", "fiance", "fiancee",
    "uncle", "aunt", "cousin",
    "grandma", "grandpa", "grandmother", "grandfather", "granny", "gramps",
    "neighbor", "neighbour", "roommate",
    # Pronouns & possessives that suggest non-self subject in a value
    "his", "her", "their", "they", "she", "he",
    # "my <relation>" — value should not start with possessive of a relation
    # (handled by the multi-word check below)
})

# Multi-word starts like "my sister", "his wife", "her brother" — must
# also be rejected even when the bare relation isn't the first word.
_THIRD_PARTY_LEADING_PATTERNS = (
    r"^(?:my|his|her|their|our)\s+(?:" + "|".join(sorted(
        {"brother", "sister", "wife", "husband", "partner", "spouse",
         "mom", "dad", "mother", "father", "son", "daughter", "child",
         "kids?", "friend", "colleague", "boss", "manager", "coworker",
         "boyfriend", "girlfriend", "fiance", "fiancee", "uncle", "aunt",
         "cousin", "grandma", "grandpa", "grandmother", "grandfather",
         "neighbor", "neighbour", "roommate", "parents?"}
    )) + r")\b",
)
_THIRD_PARTY_LEADING_RE = re.compile(
    "|".join(_THIRD_PARTY_LEADING_PATTERNS), re.IGNORECASE
)


# -------------------------------------------------------- public surface

def canonicalize_key(raw_key: str) -> str | None:
    """Return the canonical form of `raw_key` or None if the key is
    outside our allowed top-level vocabulary.

    - Exact whole-key synonym matches (e.g., 'job' -> 'employment.current')
      take precedence.
    - Then the top-level segment must be in `ALLOWED_TOP_LEVEL_KEYS`;
      otherwise the key is rejected (returns None).
    - Sub-keys are preserved verbatim (lowercased, dots normalised) once
      the top-level passes.
    """
    if not raw_key:
        return None
    # Treat space and hyphen as separator (dot). Underscore stays — it's
    # conventional inside subkeys like `opinion.typescript_generics`.
    normalised = raw_key.strip().lower().replace(" ", ".").replace("-", ".")
    # Strip leading/trailing dots, collapse repeats
    normalised = re.sub(r"\.+", ".", normalised).strip(".")
    if not normalised:
        return None
    if normalised in KEY_SYNONYMS:
        return KEY_SYNONYMS[normalised]
    top = normalised.split(".", 1)[0]
    if top not in ALLOWED_TOP_LEVEL_KEYS:
        return None
    return normalised


def value_is_third_party(value: str, key: str) -> bool:
    """True if the value text describes a third party (sister, friend,
    colleague, etc.) and the key isn't `family.*` (which is supposed to
    describe family members)."""
    if not value:
        return False
    if key.startswith("family."):
        return False
    stripped = value.strip()
    first_word = re.match(r"^([A-Za-z']+)", stripped)
    if first_word and first_word.group(1).lower() in _THIRD_PARTY_PREFIXES:
        return True
    if _THIRD_PARTY_LEADING_RE.search(stripped):
        return True
    return False


# ---------------------------------------------------- system-prompt tail

# Appended to the extraction system prompt so the LLM is nudged toward
# the canonical vocabulary BEFORE post-processing has to drop bad keys.
SYSTEM_PROMPT_GUARDRAILS = """
ALLOWED TOP-LEVEL KEYS (use ONLY these top-level prefixes; subkeys may
be free-form):
  employment, location, family, pet, diet, allergy, preference, opinion,
  event, age, relationship, hobby, project, skills, demographics

CANONICAL KEY EXAMPLES (always reuse these exact keys when applicable):
  employment.current      employment.previous       employment.title
  location.current        location.previous
  pet.dog.name            pet.cat.name
  family.sister.name      family.partner.name
  diet                    age
  allergy.<allergen>      preference.communication
  opinion.<topic>         event.move
  relationship.status     hobby.<activity>          project.current

For employment, ALWAYS use `employment.current` for the user's current
employer, even if they say "starting next Monday" or "just joined" —
the new employer IS the current employer for the purposes of memory.

SUBJECT ATTRIBUTION RULE:
Memories must describe THE USER themselves, never a third party. If the
user says "my sister Maya lives in NYC", extract ONLY:
  family.sister.name = "Maya"
Do NOT extract `location.current = "sister lives in NYC"` — that is a
third-party fact masquerading as a user fact. The same rule applies to
brother, wife, husband, mom, dad, friend, colleague, boss, etc.
"""
