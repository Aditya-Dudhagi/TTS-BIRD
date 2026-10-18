"""BIRD Benchmark Evaluation Runner for Confidence-Gated Pruner + DecoSearch.

Evaluates natural language questions against the official BIRD development set with:
1. Subgraph Margin Routing (DecoSearch vs Spider-Agent)
2. SQLite execution verification
3. Execution Accuracy (EX) computation against ground-truth SQL
4. Rate-limit pacing to respect Groq Base Tier quotas (1,000 OTPM / 30 RPM)
"""

import argparse
import json
import logging
import os
from pathlib import Path
import sqlite3
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple

# Ensure src/ is on python path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from confidence_pruner.pipeline import ConfidenceGatedPruner
from confidence_pruner.schema.loader import SchemaLoader
from confidence_pruner.schema.models import DatabaseSchema
from confidence_pruner.types import RoutingDecision
from decosearch.client import GroqClientWrapper
from decosearch.executor import SQLiteExecutor, sanitize_sql
from decosearch.pipeline import DecoSearchPipeline
from decosearch.types import BranchUsed

# Setup logger
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("BIRDEval")


def normalize_result_set(rows: List[Tuple[Any, ...]]) -> Set[Tuple[str, ...]]:
    """Normalizes SQLite query result rows for order-agnostic Execution Accuracy (EX) comparison."""
    norm_set = set()
    for row in rows:
        norm_row = []
        for val in row:
            if val is None:
                norm_row.append("NULL")
            elif isinstance(val, float):
                # Round floats to 2 decimal places to handle precision nuances
                norm_row.append(str(round(val, 2)))
            else:
                norm_row.append(str(val).strip().lower())
        norm_set.add(tuple(norm_row))
    return norm_set


class BIRDEvaluator:
    """Evaluates the Text-to-SQL architecture against the BIRD benchmark."""

    def __init__(
        self,
        dev_json_path: Path,
        tables_json_path: Path,
        databases_dir: Path,
        pace_delay_seconds: float = 2.5,
        max_refinements: int = 3,
        groq_api_key: Optional[str] = None,
    ):
        self.dev_json_path = dev_json_path
        self.tables_json_path = tables_json_path
        self.databases_dir = databases_dir
        self.pace_delay_seconds = pace_delay_seconds
        self.max_refinements = max_refinements
        
        self.groq_client = GroqClientWrapper(api_key=groq_api_key, offline_mode=False)
        self.sqlite_executor = SQLiteExecutor()
        
        # Load all BIRD table schemas into memory cache
        logger.info(f"Loading schemas from: {tables_json_path}")
        with open(tables_json_path, "r", encoding="utf-8") as f:
            tables_data = json.load(f)
        self.schemas: Dict[str, DatabaseSchema] = {
            t["db_id"]: SchemaLoader.from_dict(t) for t in tables_data
        }
        
        # Load questions
        with open(dev_json_path, "r", encoding="utf-8") as f:
            self.all_questions: List[Dict[str, Any]] = json.load(f)

    def run_eval(
        self,
        db_id: Optional[str] = None,
        limit: int = 10,
        start_idx: int = 0,
        difficulty: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Runs evaluation over a curated slice of BIRD queries."""
        filtered_queries = self.all_questions
        if db_id:
            filtered_queries = [q for q in filtered_queries if q.get("db_id") == db_id]
        if difficulty:
            filtered_queries = [q for q in filtered_queries if q.get("difficulty") == difficulty]

        selected_slice = filtered_queries[start_idx : start_idx + limit]
        total_eval = len(selected_slice)
        logger.info(f"Starting BIRD Evaluation on {total_eval} questions (db_id={db_id or 'all'}, difficulty={difficulty or 'all'})...")

        results = []
        metrics = {
            "total_questions": total_eval,
            "routed_to_decosearch": 0,
            "routed_to_spider_agent": 0,
            "decosearch_branch_a": 0,
            "decosearch_branch_b": 0,
            "decosearch_sql_valid": 0,
            "decosearch_ex_matches": 0,
            "decosearch_ex_total_tested": 0,
            "avg_pruning_time_ms": 0.0,
            "avg_decosearch_exec_time_ms": 0.0,
        }

        pruning_times = []
        sqlite_exec_times = []

        for idx, item in enumerate(selected_slice, 1):
            qid = item.get("question_id", idx)
            target_db = item.get("db_id")
            question = item.get("question")
            evidence = item.get("evidence", "")
            gold_sql = item.get("SQL", "")
            diff = item.get("difficulty", "unknown")

            db_sqlite_path = self.databases_dir / target_db / f"{target_db}.sqlite"
            if not db_sqlite_path.exists():
                logger.warning(f"Database file not found: {db_sqlite_path}. Skipping.")
                continue

            schema = self.schemas.get(target_db)
            if not schema:
                logger.warning(f"Schema not found for db: {target_db}. Skipping.")
                continue

            print("\n" + "=" * 90)
            print(f"[{idx}/{total_eval}] Question ID #{qid} | Database: {target_db} | Difficulty: {diff}")
            print(f"Query: \"{question}\"")
            if evidence:
                print(f"Evidence / Hint: \"{evidence}\"")

            # 1. Execute ground-truth SQL to get gold results
            gold_exec = self.sqlite_executor.execute(gold_sql, db_path=str(db_sqlite_path))
            gold_norm = normalize_result_set(gold_exec.rows) if gold_exec.success else set()

            # 2. Component 1: Confidence-Gated Pruner
            pruner = ConfidenceGatedPruner(schema=schema, dense_backend="fast", cross_encoder_backend="fast")
            pruning_res = pruner.prune(question, evidence=evidence)
            pruning_times.append(pruning_res.execution_metadata.get("total_pipeline_ms", 0.0))

            margin = pruning_res.margin
            decision = pruning_res.routing_decision
            print(f"\n  [Component 1: Pruner] Subgraph Margin: Δ = {margin:.4f} | Gate: [{decision.value}]")
            print(f"  Selected Tables: {', '.join(pruning_res.selected_tables)}")
            if pruning_res.bridge_tables:
                print(f"  Injected FK Bridge Tables: {', '.join(pruning_res.bridge_tables)}")

            record = {
                "question_id": qid,
                "db_id": target_db,
                "question": question,
                "gold_sql": gold_sql,
                "routing_decision": decision.value,
                "subgraph_margin": margin,
                "selected_tables": pruning_res.selected_tables,
                "bridge_tables": pruning_res.bridge_tables,
                "predicted_sql": None,
                "branch_used": None,
                "sql_valid": False,
                "ex_match": False,
            }

            # 3. Route accordingly
            if decision == RoutingDecision.DECO_SEARCH:
                metrics["routed_to_decosearch"] += 1
                deco_pipe = DecoSearchPipeline(
                    db_path=str(db_sqlite_path),
                    client=self.groq_client,
                    executor=self.sqlite_executor,
                    max_refinement_budget=self.max_refinements,
                )

                deco_res = deco_pipe.run(
                    question=question,
                    schema=schema,
                    pruning_result=pruning_res,
                    evidence=evidence,
                )

                record["predicted_sql"] = deco_res.generated_sql
                record["branch_used"] = deco_res.branch_used.value
                metrics["decosearch_ex_total_tested"] += 1

                if deco_res.branch_used == BranchUsed.BRANCH_A_DIRECT:
                    metrics["decosearch_branch_a"] += 1
                else:
                    metrics["decosearch_branch_b"] += 1

                print(f"\n  [Component 2: DecoSearch] Branch: {deco_res.branch_used.value}")
                print(f"  Generated SQL:\n    \033[96m{deco_res.generated_sql}\033[0m")

                if deco_res.execution_result and deco_res.execution_result.success:
                    metrics["decosearch_sql_valid"] += 1
                    sqlite_exec_times.append(deco_res.execution_result.execution_time_ms)
                    record["sql_valid"] = True
                    pred_norm = normalize_result_set(deco_res.execution_result.rows)

                    # Compute Execution Accuracy (EX)
                    is_match = (pred_norm == gold_norm)
                    record["ex_match"] = is_match
                    if is_match:
                        metrics["decosearch_ex_matches"] += 1
                        print(f"  Verification: \033[92mPASSED (EX Match!)\033[0m in {deco_res.execution_result.execution_time_ms} ms (Rows: {deco_res.execution_result.row_count})")
                    else:
                        print(f"  Verification: \033[93mCLEAN EXECUTION (Result set differed)\033[0m in {deco_res.execution_result.execution_time_ms} ms (Pred Rows: {deco_res.execution_result.row_count}, Gold Rows: {gold_exec.row_count})")
                else:
                    err = deco_res.execution_result.error_message if deco_res.execution_result else "Execution failed"
                    print(f"  Verification: \033[91mENGINE ERROR\033[0m ({err})")
                    if deco_res.escalate_to_spider_agent:
                        print(f"  Escalating to Spider-Agent after budget cap! Locked tables: {deco_res.locked_subgraph_tables}")

            else:
                metrics["routed_to_spider_agent"] += 1
                print("  [Routing] Ambiguity detected across competing join paths.")
                print(f"  Frozen from blind SQL generation $\\rightarrow$ Designated for Spider-Agent Uncertainty Recovery.")

            results.append(record)

            # Pacing delay between queries to respect Groq Base Tier OTPM/RPM quotas
            if idx < total_eval and self.pace_delay_seconds > 0:
                print(f"  [Pacing] Sleeping {self.pace_delay_seconds}s to preserve Groq Base Tier token quota...")
                time.sleep(self.pace_delay_seconds)

        # Aggregate metrics
        if pruning_times:
            metrics["avg_pruning_time_ms"] = round(sum(pruning_times) / len(pruning_times), 2)
        if sqlite_exec_times:
            metrics["avg_decosearch_exec_time_ms"] = round(sum(sqlite_exec_times) / len(sqlite_exec_times), 2)

        # Print summary scorecard
        self._print_scorecard(metrics)

        return {"metrics": metrics, "results": results}

    def _print_scorecard(self, metrics: Dict[str, Any]):
        total = metrics["total_questions"]
        deco_count = metrics["routed_to_decosearch"]
        spider_count = metrics["routed_to_spider_agent"]
        tested_deco = metrics["decosearch_ex_total_tested"]
        valid_sql = metrics["decosearch_sql_valid"]
        ex_matches = metrics["decosearch_ex_matches"]

        valid_pct = (valid_sql / tested_deco * 100.0) if tested_deco > 0 else 0.0
        ex_pct = (ex_matches / tested_deco * 100.0) if tested_deco > 0 else 0.0

        print("\n" + "=" * 90)
        print(" BIRD BENCHMARK EVALUATION SCORECARD")
        print("=" * 90)
        print(f" Total Evaluated Queries:           {total}")
        print(f" Routed to DecoSearch (High Conf):  {deco_count} ({deco_count/total*100:.1f}%)")
        print(f" Routed to Spider-Agent (Ambiguity):{spider_count} ({spider_count/total*100:.1f}%)")
        print("-" * 90)
        print(" DecoSearch Performance:")
        print(f"   - Branch A (Direct Single-Pass): {metrics['decosearch_branch_a']}")
        print(f"   - Branch B (DAG Decomposition):  {metrics['decosearch_branch_b']}")
        print(f"   - Valid SQLite Execution Rate:   {valid_sql}/{tested_deco} ({valid_pct:.1f}%)")
        print(f"   - Execution Accuracy (EX Match): {ex_matches}/{tested_deco} ({ex_pct:.1f}%)")
        print(f"   - Average Pruning Latency:       {metrics['avg_pruning_time_ms']} ms")
        print(f"   - Average SQLite Verification:   {metrics['avg_decosearch_exec_time_ms']} ms")
        print("=" * 90)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run BIRD benchmark evaluation.")
    parser.add_argument("--db_id", type=str, default="formula_1", help="Target BIRD database (default: formula_1)")
    parser.add_argument("--limit", type=int, default=5, help="Number of queries to evaluate (default: 5)")
    parser.add_argument("--start_idx", type=int, default=0, help="Starting index in question slice (default: 0)")
    parser.add_argument("--difficulty", type=str, default=None, help="Filter by difficulty (simple, moderate, challenging)")
    parser.add_argument("--pace", type=float, default=2.5, help="Seconds to sleep between queries for Groq rate limits")
    parser.add_argument("--max_refinements", type=int, default=3, help="Max refinement attempts before escalation (default: 3)")
    parser.add_argument("--output", type=str, default="bird_eval_results.json", help="Path to save evaluation results")

    args = parser.parse_args()

    project_root = Path(__file__).parent.parent
    dev_json = project_root / "dev_20240627" / "dev.json"
    tables_json = project_root / "dev_20240627" / "dev_tables.json"
    db_dir = project_root / "dev_20240627" / "dev_databases"

    evaluator = BIRDEvaluator(
        dev_json_path=dev_json,
        tables_json_path=tables_json,
        databases_dir=db_dir,
        pace_delay_seconds=args.pace,
        max_refinements=args.max_refinements,
    )

    out_data = evaluator.run_eval(
        db_id=args.db_id,
        limit=args.limit,
        start_idx=args.start_idx,
        difficulty=args.difficulty,
    )

    with open(project_root / args.output, "w", encoding="utf-8") as f:
        json.dump(out_data, f, indent=2)
    print(f"\nSaved detailed evaluation payload to: {args.output}")
