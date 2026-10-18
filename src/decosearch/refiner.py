"""Local Execution & Topology Refiner Loop (Stage 5).

Verifies DAG SQL against local SQLite database, intercepting runtime errors and invoking
the Topology & SQL Refiner with a strict budget cap of 2 iterations before escalating
to Spider-Agent with the locked S_1 subgraph.
"""

import json
import logging
from typing import Any, Dict, List, Optional, Tuple

from decosearch.client import (
    GroqClientWrapper,
    MODEL_REASONING,
    extract_json_from_response,
    extract_sql_from_response,
)
from decosearch.executor import SQLiteExecutor, sanitize_sql
from decosearch.prompts.refiner_prompt import (
    build_sql_refiner_prompt,
    build_topology_refiner_prompt,
)
from decosearch.types import DAGGraph, DAGNode, ExecutionResult

logger = logging.getLogger(__name__)

DEFAULT_REFINEMENT_BUDGET = 3  # Increased for BIRD benchmark exploration baseline


class TopologyRefiner:
    """Executes SQL against local SQLite and iteratively repairs errors up to budget cap."""

    def __init__(
        self,
        client: Optional[GroqClientWrapper] = None,
        executor: Optional[SQLiteExecutor] = None,
        model: str = MODEL_REASONING,
        max_budget: int = DEFAULT_REFINEMENT_BUDGET,
    ):
        self.client = client or GroqClientWrapper()
        self.executor = executor or SQLiteExecutor()
        self.model = model
        self.max_budget = max_budget

    def refine_loop(
        self,
        initial_sql: str,
        question: str,
        schema_ddl: str,
        db_path: str,
        dag: Optional[DAGGraph] = None,
        evidence: Optional[str] = None,
    ) -> Tuple[str, ExecutionResult, int, List[Dict[str, str]], bool, Optional[str]]:
        """Executes query and repairs errors or empty result sets up to budget cap.

        Returns:
            Tuple of:
            - final_sql: str
            - final_execution_result: ExecutionResult
            - refinement_iterations: int
            - history: List[Dict[str, str]]
            - escalate_to_spider_agent: bool
            - escalation_reason: Optional[str]
        """
        current_sql = sanitize_sql(initial_sql)
        history: List[Dict[str, str]] = []
        iterations = 0

        # Initial execution check
        exec_res = self.executor.execute(query=current_sql, db_path=db_path)
        # Data-level verification: Only declare success if executed cleanly AND returned active records (> 0 rows)
        if exec_res.success and exec_res.row_count > 0:
            return current_sql, exec_res, 0, history, False, None

        # Loop until clean execution with active rows or budget cap reached
        while iterations < self.max_budget:
            iterations += 1
            if not exec_res.success:
                error_msg = exec_res.error_message or "Unknown engine error"
            else:
                error_msg = (
                    "Data Engine Logic Error: The query executed cleanly without syntax errors, "
                    "but returned 0 rows (empty result set []). The filter condition or JOIN was too strict "
                    "or mismatched dirty database values. Review string filters, relax conditions "
                    "(use LIKE '%...%' or LOWER()), and verify foreign key joins to ensure active records are returned."
                )

            history.append({"sql": current_sql, "error": error_msg})

            logger.info(
                f"[Refiner Iteration {iterations}/{self.max_budget}] Intercepted error/empty set: {error_msg[:120]}..."
            )

            # Build SQL Refiner prompt with error traceback and prior attempt history
            prompt = build_sql_refiner_prompt(
                question=question,
                schema_ddl=schema_ddl,
                evidence=evidence,
                failing_sql=current_sql,
                error_message=error_msg,
                history=history,
            )

            try:
                raw_response = self.client.complete(
                    prompt=prompt,
                    model=self.model,
                    temperature=0.0,
                    response_format_json=True,
                )
                repaired_sql = extract_sql_from_response(raw_response)
                if repaired_sql:
                    current_sql = sanitize_sql(repaired_sql)
            except Exception as e:
                logger.error(f"Refinement prompt failed on iteration {iterations}: {e}")

            # Re-verify repaired SQL against SQLite
            exec_res = self.executor.execute(query=current_sql, db_path=db_path)
            if exec_res.success and exec_res.row_count > 0:
                logger.info(
                    f"[Refiner Iteration {iterations}] Repaired query executed successfully with {exec_res.row_count} active rows in {exec_res.execution_time_ms}ms!"
                )
                return current_sql, exec_res, iterations, history, False, None

        # Budget reached without active records -> Escalate to Spider-Agent
        if not exec_res.success:
            escalation_reason = (
                f"Execution failed after maximum {self.max_budget} refinement attempts. "
                f"Last engine error: {exec_res.error_message}"
            )
        else:
            escalation_reason = (
                f"Query executed without syntax errors but produced an empty result set (0 rows) "
                f"after {self.max_budget} refinement attempts. Escalating to Spider-Agent for exploratory data recovery."
            )
        logger.warning(
            f"Terminating DecoSearch. Escalating to Spider-Agent. Reason: {escalation_reason}"
        )

        return current_sql, exec_res, iterations, history, True, escalation_reason
