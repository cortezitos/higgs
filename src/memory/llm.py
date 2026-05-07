from __future__ import annotations

import json
import logging
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass

import httpx

from ..config import Settings
from .key_normalization import (
    SYSTEM_PROMPT_GUARDRAILS,
    canonicalize_key,
    value_is_third_party,
)

logger = logging.getLogger(__name__)


@dataclass
class ExtractedMemory:
    type: str  # fact | preference | opinion | event
    key: str
    value: str
    confidence: float
    supersedes_hint: bool = False  # explicit correction signal from extraction


EXTRACTION_SYSTEM_PROMPT = """You extract durable memories from conversation turns for a memory service.

Output ONLY a JSON object of the form: {"memories": [...]}.
Each memory has these fields:
  - type: one of "fact" | "preference" | "opinion" | "event"
       fact       = stable user attribute (employment, location, family, pets, demographics, projects).
       preference = persistent like/dislike, communication style, working style.
       opinion    = a stance the user expresses; opinions can change over time.
       event      = a dated activity or experience.
  - key: a stable lowercase canonical topic, dotted if hierarchical.
  - value: short third-person statement of the fact, with concrete entities.
       Bad: "they like it"  Good: "loves Berlin's transit"
  - confidence: 0.0..1.0. Use >=0.9 for explicit statements, ~0.7 for implications,
       ~0.5 for tentative. If user explicitly corrects/retracts, mark confidence 0.95.
  - is_correction: true if the user is correcting/retracting an earlier statement.

Rules:
- Extract IMPLICIT facts ("walking Biscuit this morning" -> pet.dog.name=Biscuit, type=fact, conf=0.85).
- A single user message may produce multiple memories.
- If nothing durable, return {"memories": []}.
- Skip small talk, questions to the user, and assistant chatter that doesn't reveal user attributes.
- Never invent facts not present or strongly implied in the conversation.
""" + SYSTEM_PROMPT_GUARDRAILS


class LLMClient(ABC):
    @abstractmethod
    async def extract_memories(self, conversation: str) -> list[ExtractedMemory]: ...


class OpenAILLM(LLMClient):
    def __init__(self, settings: Settings):
        self.settings = settings
        self.api_key = settings.openai_api_key or ""
        self.base_url = settings.openai_base_url.rstrip("/")
        self.model = settings.extraction_model
        self._client = httpx.AsyncClient(timeout=settings.llm_timeout_s)

    async def extract_memories(self, conversation: str) -> list[ExtractedMemory]:
        try:
            # Newer OpenAI reasoning models (gpt-5*) reject explicit
            # `temperature` and require `max_completion_tokens` instead
            # of `max_tokens`. Omit `temperature` entirely so the same
            # request shape works for both gpt-4o-mini (default 1.0)
            # and gpt-5-mini.
            # gpt-5* reasoning models spend tokens on CoT before output.
            # 1024 was empirically too low — the bench showed gpt-5-mini
            # producing fewer memories than gpt-4o-mini on identical
            # turns (IQR 17-20/20 hits, suggesting truncated output with
            # no parse error). 4096 lets the model reason AND emit a
            # complete memory list.
            payload = {
                "model": self.model,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
                    {"role": "user", "content": conversation},
                ],
                "max_completion_tokens": 4096,
            }
            resp = await self._client.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json=payload,
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
            return _parse_extraction_json(content)
        except Exception:
            logger.exception("OpenAI extraction failed; falling back to rule-based")
            return RuleBasedLLM().extract_sync(conversation)

    async def aclose(self) -> None:
        await self._client.aclose()


class AnthropicLLM(LLMClient):
    def __init__(self, settings: Settings):
        self.settings = settings
        self.api_key = settings.anthropic_api_key or ""
        self.base_url = settings.anthropic_base_url.rstrip("/")
        self.model = settings.extraction_model_anthropic
        self._client = httpx.AsyncClient(timeout=settings.llm_timeout_s)

    async def extract_memories(self, conversation: str) -> list[ExtractedMemory]:
        try:
            resp = await self._client.post(
                f"{self.base_url}/messages",
                headers={
                    "x-api-key": self.api_key,
                    "anthropic-version": "2023-06-01",
                },
                json={
                    "model": self.model,
                    "max_tokens": 1024,
                    "system": EXTRACTION_SYSTEM_PROMPT,
                    "messages": [
                        {
                            "role": "user",
                            "content": (
                                conversation
                                + "\n\nReturn only the JSON object, no prose."
                            ),
                        }
                    ],
                    "temperature": 0.1,
                },
            )
            resp.raise_for_status()
            blocks = resp.json().get("content", [])
            text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
            return _parse_extraction_json(text)
        except Exception:
            logger.exception("Anthropic extraction failed; falling back to rule-based")
            return RuleBasedLLM().extract_sync(conversation)

    async def aclose(self) -> None:
        await self._client.aclose()


class RuleBasedLLM(LLMClient):
    """Regex-and-heuristic fallback when no LLM API key is available.

    Captures the high-frequency patterns the brief explicitly calls out:
    employment, location, pets, diet/allergies, family, preferences, and
    user corrections ("actually...", "sorry not X — Y"). Coverage is narrow
    but precision is high; we use this for tests and as graceful degradation.
    """

    async def extract_memories(self, conversation: str) -> list[ExtractedMemory]:
        return self.extract_sync(conversation)

    # Common words that look like proper nouns at sentence starts but aren't
    # company / city names. Filtered post-match to keep precision high.
    _PROPER_NOUN_STOP_LIST = {
        "Home", "Work", "School", "Office", "Today", "Yesterday", "Tomorrow",
        "Now", "Then", "There", "Here", "Hi", "Hello", "Hey",
        "Yes", "No", "Ok", "Okay", "Thanks",
    }

    @classmethod
    def _is_proper_noun(cls, s: str) -> bool:
        if not s:
            return False
        s = s.strip()
        if not s or not s[0].isupper():
            return False
        if s in cls._PROPER_NOUN_STOP_LIST:
            return False
        return True

    # Words that often follow a city name but aren't part of it
    _LOCATION_STOP_WORDS = {
        "last", "ago", "back", "since", "loving", "now",
        "today", "yesterday", "year", "month", "week", "day", "recently",
    }

    @classmethod
    def _trim_location(cls, s: str) -> str:
        s = s.strip().rstrip(".,!?")
        if not s:
            return ""
        tokens = s.split()
        while tokens and tokens[-1].lower() in cls._LOCATION_STOP_WORDS:
            tokens.pop()
        return " ".join(tokens)

    def extract_sync(self, conversation: str) -> list[ExtractedMemory]:
        out: list[ExtractedMemory] = []
        user_lines = [
            self._strip_role(line)
            for line in conversation.splitlines()
            if line.lower().startswith("user:") or line.lower().startswith("[user]")
        ]
        if not user_lines:
            user_lines = [conversation]
        text_all = " ".join(user_lines)

        is_correction = bool(
            re.search(
                r"\b(actually|sorry,?\s+not|i meant|correction|let me correct)\b",
                text_all,
                re.I,
            )
        )

        # Employment ("I work at X", "I just joined X", "I'm at X",
        # "I'm working at X", "I'm starting at X", "for a job at X").
        # "joined" doesn't require a preposition.
        for m in re.finditer(
            r"\b(?:i\s+work(?:ing)?\s+(?:at|for)"
            r"|i\s+am\s+working\s+(?:at|for)"
            r"|i'?m\s+working\s+(?:at|for)"
            r"|i'?m\s+starting\s+(?:at|with)"
            r"|i'?m\s+(?:at|with)"
            r"|i\s+(?:just\s+)?joined"
            r"|i\s+(?:just\s+)?started\s+(?:at|with)"
            r"|for\s+(?:a\s+)?(?:new\s+)?(?:job|role|position)\s+(?:at|with)"
            r")\s+([A-Za-z][\w&.\- ]{1,40}?)"
            r"(?=[\.\,\!\?]|\bas\b| and | but |\bnot\b|\bnow\b|\bnext\b|$)",
            text_all,
            re.I,
        ):
            company = m.group(1).strip().rstrip(".,!?")
            if not self._is_proper_noun(company) or len(company) > 40:
                continue
            out.append(
                ExtractedMemory(
                    type="fact",
                    key="employment.current",
                    value=f"works at {company}",
                    confidence=0.95 if is_correction else 0.9,
                    supersedes_hint=is_correction,
                )
            )

        # Past employment
        for m in re.finditer(
            r"\b(?:used\s+to\s+work|previously|formerly)\s+(?:at|for|with)\s+"
            r"([A-Za-z][\w&.\- ]{1,40}?)(?=[\.\,\!\?]|$)",
            text_all,
            re.I,
        ):
            company = m.group(1).strip().rstrip(".,!?")
            if not self._is_proper_noun(company):
                continue
            out.append(
                ExtractedMemory(
                    type="fact",
                    key="employment.previous",
                    value=f"previously at {company}",
                    confidence=0.85,
                )
            )

        # Location
        for m in re.finditer(
            r"\b(?:i\s+(?:just\s+)?moved\s+to|relocat(?:ed|ing)\s+to|now\s+living\s+in|"
            r"i\s+live\s+in|(?:i'?m\s+)?based\s+in|i\s+now\s+live\s+in|living\s+in)\s+"
            r"([A-Za-z][\w\- ]{1,30}?)"
            r"(?:\s+from\s+([A-Za-z][\w\- ]{1,30}?))?"
            r"(?=[\.\,\!\?]|\bnow\b|\bsince\b|\bloving\b|\blast\b|\bago\b|\bback\b|$)",
            text_all,
            re.I,
        ):
            new_city = self._trim_location(m.group(1))
            old_city = self._trim_location(m.group(2) or "")
            if self._is_proper_noun(new_city):
                out.append(
                    ExtractedMemory(
                        type="fact",
                        key="location.current",
                        value=f"lives in {new_city}",
                        confidence=0.9,
                    )
                )
            if old_city and self._is_proper_noun(old_city):
                out.append(
                    ExtractedMemory(
                        type="fact",
                        key="location.previous",
                        value=f"previously lived in {old_city}",
                        confidence=0.85,
                    )
                )

        # Pets: "my dog X" / "I have a dog named X"
        for m in re.finditer(
            r"\b(?:my|i\s+have\s+(?:a|an|the))\s+(dog|cat|rabbit|hamster|parrot|bird)\s+"
            r"(?:named\s+)?([A-Za-z][\w\-]{1,20})\b",
            text_all,
            re.I,
        ):
            species = m.group(1).lower()
            name = m.group(2)
            if not self._is_proper_noun(name):
                continue
            out.append(
                ExtractedMemory(
                    type="fact",
                    key=f"pet.{species}.name",
                    value=f"has a {species} named {name}",
                    confidence=0.95,
                )
            )

        # Implicit pet: "walking Biscuit", "fed Biscuit"
        for m in re.finditer(
            r"\b(?:walking|walked|fed|feeding|playing\s+with)\s+([A-Za-z][\w\-]{1,20})\b",
            text_all,
            re.I,
        ):
            name = m.group(1)
            if not self._is_proper_noun(name):
                continue
            out.append(
                ExtractedMemory(
                    type="fact",
                    key="pet.unspecified.name",
                    value=f"has a pet named {name}",
                    confidence=0.7,
                )
            )

        # Diet & allergies
        if re.search(r"\b(?:i'?m\s+)?vegetarian\b", text_all, re.I):
            out.append(
                ExtractedMemory(type="fact", key="diet", value="vegetarian", confidence=0.95)
            )
        if re.search(r"\b(?:i'?m\s+)?vegan\b", text_all, re.I):
            out.append(
                ExtractedMemory(type="fact", key="diet", value="vegan", confidence=0.95)
            )
        for m in re.finditer(r"\ballergic\s+to\s+([\w\- ]{2,30})", text_all, re.I):
            allergen = m.group(1).strip().rstrip(".,!?").split(",")[0].strip()
            if not allergen:
                continue
            out.append(
                ExtractedMemory(
                    type="fact",
                    key=f"allergy.{allergen.lower()}",
                    value=f"allergic to {allergen}",
                    confidence=0.95,
                )
            )

        # Family / partner / siblings / parents
        for m in re.finditer(
            r"\bmy\s+(wife|husband|partner|spouse|girlfriend|boyfriend"
            r"|sister|brother|mom|dad|mother|father|son|daughter)"
            r"\s+(?:named\s+)?(?:is\s+)?([A-Za-z][\w\-]{1,20})\b",
            text_all,
            re.I,
        ):
            relation = m.group(1).lower()
            name = m.group(2)
            if not self._is_proper_noun(name):
                continue
            out.append(
                ExtractedMemory(
                    type="fact",
                    key=f"family.{relation}.name",
                    value=f"{relation} is {name}",
                    confidence=0.95,
                )
            )

        # Preference for concise/direct answers
        if re.search(
            r"\b(?:i\s+)?(?:prefer|like|want)\s+(?:concise|short|brief|direct|terse)\b",
            text_all,
            re.I,
        ):
            out.append(
                ExtractedMemory(
                    type="preference",
                    key="preference.communication",
                    value="prefers concise, direct answers",
                    confidence=0.9,
                )
            )

        # Opinions about programming languages / tools — covers both the
        # active-voice phrasing ("I love TypeScript") and the predicative
        # phrasing the brief calls out as part of an opinion arc
        # ("TypeScript is great", "TypeScript is annoying").
        for m in re.finditer(
            r"\bi\s+(love|hate|prefer|like|dislike|enjoy)\s+([A-Za-z][\w\+\#]{1,20})\b",
            text_all,
            re.I,
        ):
            verb = m.group(1).lower()
            target = m.group(2)
            if not self._is_proper_noun(target):
                continue
            sentiment = (
                "loves" if verb in {"love", "enjoy"} else
                "hates" if verb == "hate" else
                "dislikes" if verb == "dislike" else
                "prefers" if verb == "prefer" else
                "likes"
            )
            out.append(
                ExtractedMemory(
                    type="opinion",
                    key=f"opinion.{target.lower()}",
                    value=f"{sentiment} {target}",
                    confidence=0.8,
                )
            )

        _OPINION_ADJECTIVES_POS = {
            "great", "amazing", "awesome", "excellent", "fantastic", "wonderful",
            "fine", "good", "nice", "lovely", "solid",
        }
        _OPINION_ADJECTIVES_NEG = {
            "annoying", "bad", "terrible", "awful", "frustrating", "horrible",
            "broken", "painful", "miserable", "useless",
        }
        # Adjectives that don't carry sentiment ("Rust is fast", "Python is slow"
        # etc. — descriptive but not an opinion the user is voicing about a tool).
        # We still capture these as low-confidence opinions so the arc renders.
        # Skipping nouns / verbs that masquerade as adjectives: the closed-list
        # approach was too brittle (review v3 #C); this fallback opens the
        # door so "Rust is hairy / verbose / slow" doesn't silently miss.
        _OPINION_ADJECTIVE_STOP_WORDS = {
            # Things that follow "X is/feels" but aren't user opinions
            "the", "a", "an", "an", "my", "our", "your",
            # Pronouns, verbs, articles that re-anchor
            "going", "doing", "being", "having",
        }
        for m in re.finditer(
            r"\b([A-Z][A-Za-z\+\#]{1,20})\s+(?:is|feels|seems|gets)\s+"
            r"(?:getting\s+|kind\s+of\s+|really\s+|quite\s+|pretty\s+|so\s+)?"
            r"([a-z]{3,15})\b",
            text_all,
        ):
            target = m.group(1)
            adjective = m.group(2).lower()
            if not self._is_proper_noun(target):
                continue
            if adjective in _OPINION_ADJECTIVE_STOP_WORDS:
                continue
            if adjective in _OPINION_ADJECTIVES_POS or adjective in _OPINION_ADJECTIVES_NEG:
                conf = 0.75  # known sentiment word
            else:
                conf = 0.5  # unknown adjective — captured so arc doesn't die
            out.append(
                ExtractedMemory(
                    type="opinion",
                    key=f"opinion.{target.lower()}",
                    value=f"thinks {target} is {adjective}",
                    confidence=conf,
                )
            )

        # Age: "I'm 30", "I just turned 30", "I'm 30 years old"
        for m in re.finditer(
            r"\b(?:i'?m|i\s+am|i\s+just\s+turned)\s+(\d{1,3})(?:\s+years?\s+old)?\b",
            text_all,
            re.I,
        ):
            try:
                age = int(m.group(1))
                if 1 <= age <= 120:
                    out.append(
                        ExtractedMemory(
                            type="fact",
                            key="age",
                            value=f"is {age} years old",
                            confidence=0.9,
                        )
                    )
            except ValueError:
                pass

        # Hobby: "I play <thing>" / "I do yoga" / "I practice piano"
        _HOBBY_STOP = {
            "him", "her", "them", "this", "that", "the", "you", "me", "us",
            "it", "well", "fine", "good", "bad",
        }
        for m in re.finditer(
            r"\bi\s+(play|do|practice)\s+([a-z][a-z\-]{2,20})\b",
            text_all,
            re.I,
        ):
            verb = m.group(1).lower()
            activity = m.group(2).lower()
            if activity in _HOBBY_STOP:
                continue
            out.append(
                ExtractedMemory(
                    type="preference",
                    key=f"hobby.{activity}",
                    value=f"{verb}s {activity}",
                    confidence=0.75,
                )
            )

        # Working on / building: "working on a side project"
        for m in re.finditer(
            r"\b(?:working\s+on|building|launching|shipping)\s+(?:a|an|the|my)?\s*"
            r"([a-zA-Z][\w\- ]{3,40}?)(?=[\.\,\!\?]|\s+for\b|\s+at\b|$)",
            text_all,
            re.I,
        ):
            project = m.group(1).strip().rstrip(".,!?")
            if project.lower() in {"it", "this", "that", "them", "him", "her", "today", "tonight", "tomorrow"}:
                continue
            out.append(
                ExtractedMemory(
                    type="event",
                    key="project.current",
                    value=f"working on {project}",
                    confidence=0.7,
                )
            )

        # Marital / relationship status (handles both "I'm" and "I am")
        _SUBJ = r"\b(?:i'?m|i\s+am)\s+"
        if re.search(_SUBJ + r"married\b", text_all, re.I):
            out.append(
                ExtractedMemory(
                    type="fact",
                    key="relationship.status",
                    value="is married",
                    confidence=0.95,
                )
            )
        if re.search(_SUBJ + r"single\b", text_all, re.I):
            out.append(
                ExtractedMemory(
                    type="fact",
                    key="relationship.status",
                    value="is single",
                    confidence=0.95,
                )
            )
        if re.search(_SUBJ + r"engaged\b", text_all, re.I):
            out.append(
                ExtractedMemory(
                    type="fact",
                    key="relationship.status",
                    value="is engaged",
                    confidence=0.95,
                )
            )

        # Deduplicate by (key, value)
        seen: set[tuple[str, str]] = set()
        deduped: list[ExtractedMemory] = []
        for m in out:
            sig = (m.key, m.value.lower())
            if sig in seen:
                continue
            seen.add(sig)
            deduped.append(m)
        return deduped

    @staticmethod
    def _strip_role(line: str) -> str:
        return re.sub(r"^\s*(?:user:|\[user\])\s*", "", line, flags=re.I)


def _parse_extraction_json(content: str) -> list[ExtractedMemory]:
    """Tolerant JSON parser: strips common LLM wrappers (code fences, prose)."""
    if not content:
        return []
    s = content.strip()
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    match = re.search(r"\{.*\}", s, re.DOTALL)
    if match:
        s = match.group(0)
    try:
        data = json.loads(s)
    except json.JSONDecodeError:
        logger.warning("Could not parse extraction JSON: %s", s[:200])
        return []
    items = data.get("memories", []) if isinstance(data, dict) else []
    out: list[ExtractedMemory] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        try:
            type_ = str(item.get("type", "fact")).lower()
            if type_ not in {"fact", "preference", "opinion", "event"}:
                type_ = "fact"
            raw_key = str(item["key"]).strip().lower()
            value = str(item["value"]).strip()
            if not raw_key or not value:
                continue

            # Canonicalise the key (collapse synonyms, enforce closed
            # top-level vocabulary). Bug from review v5: LLM invented
            # `employment.start` and `employment.title` for what should
            # have been `employment.current`, defeating supersession.
            key = canonicalize_key(raw_key)
            if key is None:
                logger.debug("Dropping memory with non-canonical key: %s", raw_key)
                continue

            # Subject-attribution filter. Bug from review v5: LLM stored
            # "sister lives in NYC" as user's location.current. Reject
            # any value that begins with a third-party-relation noun
            # unless the key is `family.*` (which IS supposed to describe
            # family members).
            if value_is_third_party(value, key):
                logger.debug("Dropping third-party value at %s: %r", key, value)
                continue

            conf = float(item.get("confidence", 0.7))
            conf = max(0.0, min(1.0, conf))
            is_corr = bool(item.get("is_correction", False))
            out.append(
                ExtractedMemory(
                    type=type_,
                    key=key,
                    value=value,
                    confidence=conf,
                    supersedes_hint=is_corr,
                )
            )
        except (KeyError, TypeError, ValueError):
            continue
    return out


def make_llm_client(settings: Settings) -> LLMClient:
    if settings.llm_provider == "openai" and settings.openai_api_key:
        return OpenAILLM(settings)
    if settings.llm_provider == "anthropic" and settings.anthropic_api_key:
        return AnthropicLLM(settings)
    return RuleBasedLLM()
