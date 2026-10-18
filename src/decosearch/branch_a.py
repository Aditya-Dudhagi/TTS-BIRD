"""Branch A: Single-Pass Direct Generation with immediate SQLite verification."""

import logging
from typing import Optional, Tuple
from decosearch.client import GroqClientWrapper, MODEL_FAST, extract_json_from_response
from decosearch.executor import SQLiteExecutor, sanitize_sql
from decosearch.prompts.generator_prompt import build_generator_prompt
from decosearch.types import ExecutionResult

logger = logging.getLogger(__name__)


class BranchAGenerator:
    """Handles fast, single-pass direct SQL generation with zero-retry SQLite triage."""

    def __init__(
        self,
        client: Optional[GroqClientWrapper] = None,
        executor: Optional[SQLiteExecutor] = None,
        model: str = MODEL_FAST,
    ):
        self.client = client or GroqClientWrapper()
        self.executor = executor or SQLiteExecutor()
        self.model = model

    def generate(
        self,
        question: str,
        schema_ddl: str,
        evidence: Optional[str] = None,
    ) -> Tuple[str, str]:
        """Generates a single-shot SQLite query using greedy decoding (T=0).

        Returns:
            Tuple of (sql_query, reasoning)
        """
        prompt = build_generator_prompt(
            question=question,
            schema_ddl=schema_ddl,
            evidence=evidence,
            db_type="SQLite",
        )

        raw_response = self.client.complete(
            prompt=prompt,
            model=self.model,
            temperature=0.0,  # Strict greedy decoding (T=0)
            response_format_json=True,
        )

        data = extract_json_from_response(raw_response)
        sql = data.get("SQL", "")
        reasoning = data.get("chain_of_thought_reasoning", "")

        # Fallback if model returned SQL without json keys
        if not sql and "select" in raw_response.lower():
            sql = sanitize_sql(raw_response)

        return sanitize_sql(sql), reasoning

    def run_and_triage(
        self,
        question: str,
        schema_ddl: str,
        db_path: str,
        evidence: Optional[str] = None,
    ) -> Tuple[str, ExecutionResult]:
        """Generates SQL and verifies immediately against the local .sqlite file.

        Triage Rules:
        - Pass: cursor.execute runs cleanly without database error -> Return SQL and ExecutionResult.
        - Fail: Database engine error (e.g. no such column, syntax error) -> Do not waste tokens
          on repeated direct attempts. Immediately escalate to Branch B.
        """
        sql, _ = self.generate(question=question, schema_ddl=schema_ddl, evidence=evidence)

        if not sql:
            # Empty generation counts as triage failure
            return "", ExecutionResult(
                success=False,
                error_message="Branch A produced an empty SQL query string.",
            )

        exec_res = self.executor.execute(query=sql, db_path=db_path)
        return sql, exec_res
