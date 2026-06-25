"""Shared utilities for configuration loading and logging."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent


def load_env(env_path: Path | None = None) -> None:
    """Load environment variables from the project .env file."""
    path = env_path or PROJECT_ROOT / ".env"
    if path.exists():
        load_dotenv(path)
        logging.getLogger(__name__).debug("Loaded environment from %s", path)


def get_google_api_key() -> str:
    """Return the Google API key from .env or environment variables."""
    load_env()
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GOOGLE_API_KEY is required. Set it in .env or as an environment variable."
        )
    return api_key


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load project configuration from YAML file."""
    path = config_path or PROJECT_ROOT / "config.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    if not isinstance(config, dict):
        raise ValueError(f"Invalid configuration format in {path}")

    return config


def setup_logging(level: str = "INFO") -> None:
    """Configure root logger with a consistent format."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def resolve_path(relative_path: str) -> Path:
    """Resolve a path relative to the project root."""
    return PROJECT_ROOT / relative_path
