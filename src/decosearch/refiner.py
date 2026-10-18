"""Local Execution & Topology Refiner Loop (Stage 5).

Verifies DAG SQL against local SQLite database, intercepting runtime errors and invoking
the Topology & SQL Refiner with a strict budget cap of 2 iterations before escalating
to Spider-Agent with the locked S_1 subgraph.
"""

import json
import logging
from typing import Any, Dict, List, Optional, Tuple

from decosearch.client import GroqClientWrapper, MODEL_REASONING, extract_json_from_response
from decosearch.executor import SQLiteExecutor, sanitize_sql
from decosearch.prompts.refiner_prompt import (
    build_sql_refiner_prompt,
    build_topology_refiner_prompt,
)
from decosearch.types import DAGGraph, DAGNode, ExecutionResult

logger = logging.getLogger(__name__)

MAX_REFINEMENT_BUDGET = 2  # Hard termination cap per specification


class TopologyRefiner:
    """Executes SQL against local SQLite and iteratively repairs errors up to budget cap."""

    def __init__(
        self,
        client: Optional[GroqClientWrapper] = None,
        executor: Optional[SQLiteExecutor] = None,
        model: str = MODEL_REASONING,
        max_budget: int = MAX_REFINEMENT_BUDGET,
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
        """Executes query and repairs errors up to 2 iterations.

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
        if exec_res.success:
            return current_sql, exec_res, 0, history, False, None

        # Loop until clean execution or budget cap reached
        while iterations < self.max_budget:
            iterations += 1
            error_msg = exec_res.error_message or "Unknown execution error"
            history.append({"sql": current_sql, "error": error_msg})

            logger.info(
                f"[Refiner Iteration {iterations}/{self.max_budget}] Intercepted error: {error_msg}"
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
                data = extract_json_from_response(raw_response)
                repaired_sql = data.get("SQL", "")
                if not repaired_sql and "select" in raw_response.lower():
                    repaired_sql = sanitize_sql(raw_response)

                if repaired_sql:
                    current_sql = sanitize_sql(repaired_sql)
            except Exception as e:
                logger.error(f"Refinement prompt failed on iteration {iterations}: {e}")

            # Re-verify repaired SQL against SQLite
            exec_res = self.executor.execute(query=current_sql, db_path=db_path)
            if exec_res.success:
                logger.info(
                    f"[Refiner Iteration {iterations}] Repaired query executed successfully in {exec_res.execution_time_ms}ms!"
                )
                return current_sql, exec_res, iterations, history, False, None

        # Hard termination cap of 2 reached without clean execution -> Escalate to Spider-Agent
        escalation_reason = (
            f"Execution failed after maximum {self.max_budget} refinement attempts. "
            f"Last engine error: {exec_res.error_message}"
        )
        logger.warning(
            f"Terminating DecoSearch. Escalating to Spider-Agent. Reason: {escalation_reason}"
        )

        return current_sql, exec_res, iterations, history, True, escalation_reason
