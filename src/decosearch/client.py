import json
import logging
import re
import time
from typing import Any, Dict, List, Optional

from groq import (
    APIConnectionError as GroqSDKConnectionError,
    APIStatusError as GroqSDKStatusError,
    AuthenticationError as GroqSDKAuthenticationError,
    Groq,
    NotFoundError as GroqSDKNotFoundError,
    RateLimitError as GroqSDKRateLimitError,
)

from .config import get_groq_api_key, groq_key_unavailable_message

logger = logging.getLogger(__name__)

MODEL_FAST = "openai/gpt-oss-20b"
MODEL_REASONING = "qwen/qwen3.8-27b"


class GroqConfigurationError(RuntimeError):
    """Raised when live Groq use is requested without a configured API key."""


class GroqAuthenticationError(RuntimeError):
    """Raised when Groq rejects the configured API key."""


class GroqModelError(RuntimeError):
    """Raised when Groq does not recognize a configured model."""


class GroqAPIError(RuntimeError):
    """Raised when a Groq request fails for another upstream reason."""


def extract_json_from_response(text: str) -> Dict[str, Any]:
    """Robustly extracts JSON object from LLM response text."""
    # 1. Try finding json inside markdown code blocks ```json ... ```
    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except Exception:
            pass

    # 2. Try finding outermost { ... }
    match_braces = re.search(r"(\{.*\})", text, re.DOTALL)
    if match_braces:
        try:
            return json.loads(match_braces.group(1))
        except Exception:
            pass

    # 3. Direct parse
    try:
        return json.loads(text.strip())
    except Exception:
        pass

    return {}


def extract_sql_from_response(text: str) -> str:
    """Robustly extracts SQL query string from JSON, markdown, or raw LLM output."""
    data = extract_json_from_response(text)
    if isinstance(data, dict):
        for key in ["SQL", "sql", "query", "Sql", "sub_sql", "final_sql"]:
            val = data.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()

    # Fallback to extracting from markdown code block
    match_sql = re.search(r"```(?:sql)?\s*([Ss][Ee][Ll][Ee][Cc][Tt][\s\S]+?|[Ww][Ii][Tt][Hh][\s\S]+?)\s*```", text)
    if match_sql:
        return match_sql.group(1).strip()

    # Direct match: Must be a syntactically plausible SELECT ... FROM or WITH ... AS statement
    sql_pattern = re.compile(
        r'(?:^|[^\w])((?:WITH\s+[a-zA-Z0-9_]+\s+AS\s*\([\s\S]+?\)\s*SELECT\b[\s\S]+?\bFROM\b[\s\S]+?|SELECT\b[\s\S]+?\bFROM\b[\s\S]+?))(?:;|\Z)',
        re.IGNORECASE
    )
    match_direct = sql_pattern.search(text)
    if match_direct:
        raw_sql = match_direct.group(1).strip()
        raw_sql = re.sub(r"```.*$", "", raw_sql, flags=re.DOTALL).strip()
        return raw_sql

    return ""


class GroqClientWrapper:
    """Wrapper around Groq API for deterministic greedy decoding (T=0)."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        default_model: str = MODEL_FAST,
        offline_mode: bool = False,
    ):
        self.api_key = api_key or get_groq_api_key()
        self.default_model = default_model
        self.offline_mode = offline_mode
        if not self.offline_mode and not self.api_key:
            raise GroqConfigurationError(groq_key_unavailable_message())
        if not self.offline_mode:
            self.client: Optional[Groq] = Groq(api_key=self.api_key)
        else:
            self.client = None

    def complete(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 768,  # Respect Groq base tier 1000 OTPM limit
        response_format_json: bool = False,
    ) -> str:
        """Sends chat completion to Groq with greedy decoding T=0."""
        target_model = model or self.default_model

        if self.offline_mode:
            return self._mock_fallback(prompt, target_model)
        if self.client is None:
            raise GroqConfigurationError(groq_key_unavailable_message())

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        # Cap max_tokens to 768 for models with 1000 token output limit in base tier
        effective_max_tokens = min(max_tokens, 768)

        kwargs: Dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": effective_max_tokens,
        }
        if response_format_json:
            kwargs["response_format"] = {"type": "json_object"}

        for attempt in range(4):
            try:
                resp = self.client.chat.completions.create(**kwargs)
                return resp.choices[0].message.content or ""
            except Exception as e:
                err_str = str(e)
                if isinstance(e, GroqSDKAuthenticationError):
                    raise GroqAuthenticationError(
                        "Groq rejected the configured API key (HTTP 401). "
                        "Verify GROQ_API_KEY and restart the backend."
                    ) from e
                if isinstance(e, GroqSDKNotFoundError) or self._is_invalid_model_error(e):
                    raise GroqModelError(
                        f"Groq does not recognize model '{target_model}'. "
                        "Check the configured model name against the Groq models API."
                    ) from e

                # Rate limit retry handling (429)
                if isinstance(e, GroqSDKRateLimitError) or "429" in err_str or "rate_limit" in err_str.lower():
                    retry_wait = 3.0 * (attempt + 1)
                    match_s = re.search(r"try again in ([\d\.]+)s", err_str)
                    match_ms = re.search(r"try again in ([\d\.]+)ms", err_str)
                    if match_s:
                        retry_wait = max(retry_wait, float(match_s.group(1)) + 1.0)
                    elif match_ms:
                        retry_wait = max(retry_wait, (float(match_ms.group(1)) / 1000.0) + 1.0)
                    logger.warning(
                        f"Groq rate limit on {target_model} "
                        f"(attempt {attempt + 1}/4); retrying after {retry_wait:.1f}s."
                    )
                    time.sleep(retry_wait)
                    if attempt == 3:
                        raise GroqAPIError(
                            f"Groq rate limit persisted after {attempt + 1} attempts."
                        ) from e
                    continue

                # If Groq strict JSON validation failed due to token limits, retry without response_format
                if "json_validate_failed" in err_str and "response_format" in kwargs:
                    try:
                        kwargs_fallback = dict(kwargs)
                        kwargs_fallback.pop("response_format", None)
                        resp = self.client.chat.completions.create(**kwargs_fallback)
                        return resp.choices[0].message.content or ""
                    except Exception:
                        pass

                # If Groq reports token limit exceedance, retry with 500 tokens
                if "limit" in err_str.lower() and effective_max_tokens > 500:
                    try:
                        kwargs["max_tokens"] = 500
                        resp = self.client.chat.completions.create(**kwargs)
                        return resp.choices[0].message.content or ""
                    except Exception:
                        pass

                if attempt == 3:
                    if isinstance(e, GroqSDKConnectionError):
                        raise GroqAPIError(
                            "Could not connect to Groq. Check network connectivity and Groq service status."
                        ) from e
                    if isinstance(e, GroqSDKStatusError):
                        raise GroqAPIError(
                            f"Groq request failed with HTTP {e.status_code} on model '{target_model}'."
                        ) from e
                    raise GroqAPIError(
                        f"Groq request failed on model '{target_model}' "
                        f"({type(e).__name__})."
                    ) from e

    @staticmethod
    def _is_invalid_model_error(error: Exception) -> bool:
        status_code = getattr(error, "status_code", None)
        if status_code != 400:
            return False
        message = str(error).lower()
        return "model" in message and any(
            phrase in message
            for phrase in ("not found", "does not exist", "unsupported", "invalid")
        )

    def _mock_fallback(self, prompt: str, model: str) -> str:
        """Deterministic mock response for offline unit testing."""
        prompt_lower = prompt.lower()
        if "needs_decomposition" in prompt_lower or "judger" in prompt_lower:
            if "and" in prompt_lower and ("transaction" in prompt_lower or "accident" in prompt_lower or "highest" in prompt_lower):
                return json.dumps({
                    "needs_decomposition": True,
                    "reasoning": "Multi-phase aggregation requiring intermediate filtering."
                })
            return json.dumps({
                "needs_decomposition": False,
                "reasoning": "Standard relational lookup solvable in single pass."
            })
        elif "nodes" in prompt_lower and "edges" in prompt_lower:
            return json.dumps({
                "nodes": [
                    {"id": 1, "question": "Filter entities"},
                    {"id": 0, "question": "Aggregate metrics for @[1]"}
                ],
                "edges": [[0, 1]]
            })
        else:
            return json.dumps({"SQL": "SELECT 1;"})
