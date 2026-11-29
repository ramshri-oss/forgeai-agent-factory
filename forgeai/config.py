"""Configuration management for ForgeAI."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field


def load_env(dotenv_path: Optional[Path] = None) -> None:
    """Load environment variables from .env if present."""
    if dotenv_path and dotenv_path.exists():
        load_dotenv(dotenv_path=dotenv_path, override=False)
    else:
        load_dotenv(override=False)


class ForgeConfig(BaseModel):
    """Runtime configuration for the ForgeAI factory and agent runner."""

    api_key: str = Field(
        default_factory=lambda: (
            os.getenv("FORGEAI_API_KEY")
            or os.getenv("OPENAI_API_KEY")
            or os.getenv("GROQ_API_KEY")
            or os.getenv("OPENROUTER_API_KEY")
            or ""
        )
    )
    base_url: str = Field(
        default_factory=lambda: (
            os.getenv("FORGEAI_BASE_URL")
            or os.getenv("OPENAI_BASE_URL")
            or "https://api.openai.com/v1"
        )
    )
    model: str = Field(
        default_factory=lambda: os.getenv("FORGEAI_MODEL") or "gpt-4o-mini"
    )
    judge_model: str = Field(
        default_factory=lambda: (
            os.getenv("FORGEAI_JUDGE_MODEL")
            or os.getenv("FORGEAI_MODEL")
            or "gpt-4o-mini"
        )
    )
    embedding_backend: str = Field(
        default_factory=lambda: os.getenv("FORGEAI_EMBEDDING_BACKEND") or "tfidf"
    )
    embedding_model: str = Field(
        default_factory=lambda: os.getenv("FORGEAI_EMBEDDING_MODEL") or "all-MiniLM-L6-v2"
    )
    max_tokens_budget: int = Field(
        default_factory=lambda: int(os.getenv("FORGEAI_MAX_TOKENS") or "250000")
    )
    max_latency_sec: float = Field(
        default_factory=lambda: float(os.getenv("FORGEAI_MAX_LATENCY_SEC") or "600")
    )
    max_iterations: int = 3
    target_pass_rate: float = 0.90
    min_improvement_delta: float = 0.02
    request_timeout_sec: float = 60.0
    seed: int = 42

    @classmethod
    def from_env(cls, dotenv_path: Optional[Path] = None, **overrides) -> "ForgeConfig":
        load_env(dotenv_path)
        clean_overrides = {k: v for k, v in overrides.items() if v is not None}
        return cls(**clean_overrides)


PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"


def load_prompt(name: str) -> str:
    """Load a committed prompt template from forgeai/prompts/."""
    path = PROMPTS_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Prompt template not found: {path}")
    return path.read_text(encoding="utf-8")
