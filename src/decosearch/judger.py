"""LLM Judger for complexity routing (Stage 2)."""

import logging
from typing import Optional
from decosearch.client import (
    GroqAPIError,
    GroqAuthenticationError,
    GroqClientWrapper,
    GroqConfigurationError,
    GroqModelError,
    MODEL_FAST,
    extract_json_from_response,
)
from decosearch.prompts.judger_prompt import build_judger_prompt
from decosearch.types import JudgerResult, QueryComplexity

logger = logging.getLogger(__name__)


class LLMJudger:
    """Classifies query complexity into simple vs complex using greedy decoding (T=0)."""

    def __init__(
        self,
        client: Optional[GroqClientWrapper] = None,
        model: str = MODEL_FAST,
    ):
        self.client = client or GroqClientWrapper()
        self.model = model

    def judge(
        self,
        question: str,
        schema_ddl: str,
        evidence: Optional[str] = None,
    ) -> JudgerResult:
        """Evaluates whether the incoming query is structurally flat or requires decomposition."""
        prompt = build_judger_prompt(question=question, schema_ddl=schema_ddl, evidence=evidence)

        try:
            raw_response = self.client.complete(
                prompt=prompt,
                model=self.model,
                temperature=0.0,  # Strict greedy decoding as required
                response_format_json=True,
            )
            data = extract_json_from_response(raw_response)
            needs_decomp = bool(data.get("needs_decomposition", False))
            reasoning = data.get("reasoning", "Decided by LLM Judger criteria.")
        except (
            GroqAPIError,
            GroqAuthenticationError,
            GroqConfigurationError,
            GroqModelError,
        ):
            raise
        except Exception as e:
            logger.warning(
                "LLM Judger response could not be processed (%s). "
                "Defaulting to Direct SQL (Branch A).",
                type(e).__name__,
            )
            needs_decomp = False
            reasoning = "Judger response could not be processed; using direct SQL."

        complexity = QueryComplexity.COMPLEX if needs_decomp else QueryComplexity.SIMPLE

        return JudgerResult(
            needs_decomposition=needs_decomp,
            complexity=complexity,
            reasoning=reasoning,
            model_used=self.model,
        )
