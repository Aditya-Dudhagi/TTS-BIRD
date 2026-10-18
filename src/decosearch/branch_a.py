"""Branch A: Single-Pass Direct Generation with immediate SQLite verification."""

import logging
from typing import Optional, Tuple
from decosearch.client import (
    GroqClientWrapper,
    MODEL_FAST,
    extract_json_from_response,
    extract_sql_from_response,
)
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
        sql = extract_sql_from_response(raw_response)
        reasoning = data.get("chain_of_thought_reasoning", "")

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
        
        # Data-level check: Empty set (0 rows) indicates logical/filter mismatch
        if exec_res.success and exec_res.row_count == 0:
            return sql, ExecutionResult(
                success=False,
                rows=[],
                column_names=exec_res.column_names,
                row_count=0,
                error_message="Empty set returned (0 rows). The query ran cleanly but returned no active records. Escalating to Branch B for decomposition and fuzzy matching.",
                execution_time_ms=exec_res.execution_time_ms,
            )

        return sql, exec_res
