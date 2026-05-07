from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class Settings:
    auth_token: str | None = None
    db_path: str = "/data/memory.db"

    llm_provider: str = "rule_based"  # openai | anthropic | rule_based
    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    anthropic_api_key: str | None = None
    anthropic_base_url: str = "https://api.anthropic.com/v1"
    extraction_model: str = "gpt-4o-mini"
    extraction_model_anthropic: str = "claude-haiku-4-5-20251001"

    embedding_provider: str = "hash"  # openai | hash
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 256

    rrf_k: int = 60
    vector_top_k: int = 30
    bm25_top_k: int = 30

    # Reranker: "none" | "llm". `llm` is opt-in and requires an API key.
    reranker: str = "none"
    rerank_top_k: int = 10

    # Recall context budget split (must sum to ~1.0)
    budget_facts: float = 0.45
    budget_query: float = 0.45
    budget_recent: float = 0.10

    # Networking
    llm_timeout_s: float = 30.0
    embedding_timeout_s: float = 15.0

    @classmethod
    def from_env(cls) -> "Settings":
        s = cls()
        s.auth_token = os.getenv("MEMORY_AUTH_TOKEN") or None
        s.db_path = os.getenv("DB_PATH", s.db_path)

        s.openai_api_key = os.getenv("OPENAI_API_KEY") or None
        s.openai_base_url = os.getenv("OPENAI_BASE_URL", s.openai_base_url)
        s.anthropic_api_key = os.getenv("ANTHROPIC_API_KEY") or None
        s.anthropic_base_url = os.getenv("ANTHROPIC_BASE_URL", s.anthropic_base_url)
        s.extraction_model = os.getenv("EXTRACTION_MODEL", s.extraction_model)
        s.extraction_model_anthropic = os.getenv(
            "EXTRACTION_MODEL_ANTHROPIC", s.extraction_model_anthropic
        )

        # LLM auto-selection
        provider = os.getenv("LLM_PROVIDER", "auto").lower()
        if provider == "auto":
            if s.openai_api_key:
                s.llm_provider = "openai"
            elif s.anthropic_api_key:
                s.llm_provider = "anthropic"
            else:
                s.llm_provider = "rule_based"
        else:
            s.llm_provider = provider

        # Embedding auto-selection
        emb_provider = os.getenv("EMBEDDING_PROVIDER", "auto").lower()
        if emb_provider == "auto":
            s.embedding_provider = "openai" if s.openai_api_key else "hash"
        else:
            s.embedding_provider = emb_provider

        s.embedding_model = os.getenv("EMBEDDING_MODEL", s.embedding_model)
        if s.embedding_provider == "openai":
            # text-embedding-3-small => 1536; text-embedding-3-large => 3072
            default_dim = 1536 if "small" in s.embedding_model else 3072
            s.embedding_dim = int(os.getenv("EMBEDDING_DIM", str(default_dim)))
        else:
            s.embedding_dim = int(os.getenv("EMBEDDING_DIM", "256"))

        s.reranker = os.getenv("RERANKER", "none").lower()
        s.rerank_top_k = int(os.getenv("RERANK_TOP_K", str(s.rerank_top_k)))

        return s
