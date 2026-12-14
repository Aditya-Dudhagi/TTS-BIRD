"""Centralized Groq configuration for the backend."""

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"

load_dotenv(dotenv_path=ENV_FILE, override=False)


def get_groq_api_key() -> Optional[str]:
    """Return the configured Groq key, accepting API_KEY as a legacy alias."""
    return os.getenv("GROQ_API_KEY") or os.getenv("API_KEY")


def groq_key_unavailable_message() -> str:
    return (
        "GROQ_API_KEY is not configured. Set it in the backend environment or "
        f"in {ENV_FILE}, then restart the backend. A legacy API_KEY setting is "
        "also accepted."
    )
