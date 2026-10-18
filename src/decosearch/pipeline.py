"""Component 2: DecoSearch Pipeline (SQLite Execution).

Orchestrates:
1. Context Ingestion & Dynamic DDL Prompt Construction (Pruned S_1 DDL)
2. LLM Judger (Complexity Routing via openai/gpt-oss-20b)
3. Branch A (Single-Pass Direct Generation & Immediate SQLite Verification)
4. Branch B (DAG Decomposition via qwen/qwen3.8-27b)
5. Local Execution & Topology Refiner Loop (Max 2 Cap -> Spider-Agent Escalation)
"""

import logging
from typing import List, Optional

from confidence_pruner.schema.models import DatabaseSchema
from confidence_pruner.types import PruningResult
from decosearch.branch_a import BranchAGenerator
from decosearch.branch_b import DAGDecomposer
from decosearch.client import GroqClientWrapper
from decosearch.executor import SQLiteExecutor
from decosearch.judger import LLMJudger
from decosearch.prompts.ddl_serializer import SQLiteDDLSerializer
from decosearch.refiner import TopologyRefiner
from decosearch.types import (
    BranchUsed,
    DecoSearchResult,
    ExecutionResult,
    JudgerResult,
    QueryComplexity,
)

logger = logging.getLogger(__name__)


class DecoSearchPipeline:
    """Full implementation of Component 2: DecoSearch generation and verification layer."""

    def __init__(
        self,
        db_path: str,
        client: Optional[GroqClientWrapper] = None,
        executor: Optional[SQLiteExecutor] = None,
        max_refinement_budget: int = 3,
    ):
        self.db_path = db_path
        self.client = client or GroqClientWrapper()
        self.executor = executor or SQLiteExecutor(db_path=db_path)
        self.judger = LLMJudger(client=self.client)
        self.branch_a = BranchAGenerator(client=self.client, executor=self.executor)
        self.branch_b = DAGDecomposer(client=self.client)
        self.refiner = TopologyRefiner(
            client=self.client,
            executor=self.executor,
            max_budget=max_refinement_budget,
        )

    def run(
        self,
        question: str,
        schema: DatabaseSchema,
        pruning_result: PruningResult,
        evidence: Optional[str] = None,
    ) -> DecoSearchResult:
        """Executes DecoSearch pipeline using winning subgraph S_1 from Component 1."""
        # Extract locked S_1 subgraph tables to preserve for Spider-Agent if needed
        if pruning_result.primary_subgraph and pruning_result.primary_subgraph.tables:
            locked_tables = list(pruning_result.primary_subgraph.tables)
        else:
            locked_tables = list(pruning_result.selected_tables)

        # Stage 1: Context Ingestion & Dynamic SQLite DDL Prompt Construction
        schema_ddl = SQLiteDDLSerializer.serialize_pruned_subgraph(
            schema=schema,
            pruning_result=pruning_result,
            evidence=evidence,
        )

        # Stage 2: LLM Judger Complexity Routing (openai/gpt-oss-20b, T=0)
        judger_res = self.judger.judge(
            question=question,
            schema_ddl=schema_ddl,
            evidence=evidence,
        )

        branch_a_attempted = False
        branch_a_error: Optional[str] = None

        # Stage 3: Branch A (Single-Pass Direct Generation)
        if judger_res.complexity == QueryComplexity.SIMPLE:
            branch_a_attempted = True
            sql_a, exec_a = self.branch_a.run_and_triage(
                question=question,
                schema_ddl=schema_ddl,
                db_path=self.db_path,
                evidence=evidence,
            )

            if exec_a.success:
                # Triage PASS: Exit directly and return payload
                logger.info("Branch A passed direct SQLite verification. Returning result.")
                return DecoSearchResult(
                    query=question,
                    generated_sql=sql_a,
                    branch_used=BranchUsed.BRANCH_A_DIRECT,
                    judger_result=judger_res,
                    branch_a_attempted=True,
                    branch_a_error=None,
                    execution_result=exec_a,
                    escalate_to_spider_agent=False,
                    locked_subgraph_tables=locked_tables,
                )
            else:
                # Triage FAIL: Escalate immediately to Branch B (no direct retry)
                branch_a_error = exec_a.error_message
                logger.warning(
                    f"Branch A verification failed: {branch_a_error}. Escalating to Branch B (DAG)."
                )

        # Stage 4: Branch B (DAG Decomposition via qwen/qwen3.8-27b)
        dag = self.branch_b.decompose(
            question=question,
            schema_ddl=schema_ddl,
            evidence=evidence,
        )
        initial_dag_sql = self.branch_b.generate_dag_sql(
            dag=dag,
            question=question,
            schema_ddl=schema_ddl,
            evidence=evidence,
        )

        # Stage 5: Local Execution & Topology Refiner Loop (Max 2 cap)
        (
            final_sql,
            exec_res,
            refinement_iters,
            history,
            escalate_spider,
            escalate_reason,
        ) = self.refiner.refine_loop(
            initial_sql=initial_dag_sql,
            question=question,
            schema_ddl=schema_ddl,
            db_path=self.db_path,
            dag=dag,
            evidence=evidence,
        )

        return DecoSearchResult(
            query=question,
            generated_sql=final_sql,
            branch_used=BranchUsed.BRANCH_B_DAG,
            judger_result=judger_res,
            branch_a_attempted=branch_a_attempted,
            branch_a_error=branch_a_error,
            dag_graph=dag,
            refinement_iterations=refinement_iters,
            refinement_history=history,
            execution_result=exec_res,
            escalate_to_spider_agent=escalate_spider,
            escalation_reason=escalate_reason,
            locked_subgraph_tables=locked_tables,
        )
