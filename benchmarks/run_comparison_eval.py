"""Runner script to evaluate the exact 3 slices requested by the user:
- formula_1 (Slice 1): 3 queries (start_idx=0, limit=3)
- formula_1 (Slice 2): 5 queries (start_idx=3, limit=5)
- california_schools: 3 queries (start_idx=0, limit=3)
Total: 11 queries.
Prints individual slice metrics, combined totals, and side-by-side comparison.
"""

import json
from pathlib import Path
from benchmarks.run_bird_eval import BIRDEvaluator

def main():
    project_root = Path(__file__).parent.parent
    dev_json = project_root / "dev_20240627" / "dev.json"
    tables_json = project_root / "dev_20240627" / "dev_tables.json"
    db_dir = project_root / "dev_20240627" / "dev_databases"

    evaluator = BIRDEvaluator(
        dev_json_path=dev_json,
        tables_json_path=tables_json,
        databases_dir=db_dir,
        pace_delay_seconds=3.0,
        max_refinements=3,
    )

    slices = [
        {"name": "formula_1 (Slice 1)", "db_id": "formula_1", "start_idx": 0, "limit": 3},
        {"name": "formula_1 (Slice 2)", "db_id": "formula_1", "start_idx": 3, "limit": 5},
        {"name": "california_schools", "db_id": "california_schools", "start_idx": 0, "limit": 3},
    ]

    all_metrics = {}
    all_results = {}

    for s in slices:
        name = s["name"]
        print("\n" + "#" * 90)
        print(f" RUNNING BENCHMARK SLICE: {name}")
        print("#" * 90)
        out = evaluator.run_eval(
            db_id=s["db_id"],
            limit=s["limit"],
            start_idx=s["start_idx"],
        )
        all_metrics[name] = out["metrics"]
        all_results[name] = out["results"]

    # Calculate Combined
    total_q = sum(m["total_questions"] for m in all_metrics.values())
    deco_q = sum(m["routed_to_decosearch"] for m in all_metrics.values())
    spider_q = sum(m["routed_to_spider_agent"] for m in all_metrics.values())
    branch_a = sum(m["decosearch_branch_a"] for m in all_metrics.values())
    branch_b = sum(m["decosearch_branch_b"] for m in all_metrics.values())
    tested_deco = sum(m["decosearch_ex_total_tested"] for m in all_metrics.values())
    valid_sql = sum(m["decosearch_sql_valid"] for m in all_metrics.values())
    ex_matches = sum(m["decosearch_ex_matches"] for m in all_metrics.values())
    
    avg_prune = round(sum(m["avg_pruning_time_ms"] * m["total_questions"] for m in all_metrics.values()) / total_q, 2)
    total_exec_tested = sum(m["decosearch_sql_valid"] for m in all_metrics.values())
    avg_exec = round(sum(m["avg_decosearch_exec_time_ms"] * m["decosearch_sql_valid"] for m in all_metrics.values()) / max(1, total_exec_tested), 2)

    combined_metric = {
        "total_questions": total_q,
        "routed_to_decosearch": deco_q,
        "routed_to_spider_agent": spider_q,
        "decosearch_branch_a": branch_a,
        "decosearch_branch_b": branch_b,
        "decosearch_ex_total_tested": tested_deco,
        "decosearch_sql_valid": valid_sql,
        "decosearch_ex_matches": ex_matches,
        "avg_pruning_time_ms": avg_prune,
        "avg_decosearch_exec_time_ms": avg_exec,
    }
    all_metrics["Combined"] = combined_metric

    output_payload = {
        "metrics": all_metrics,
        "results": all_results,
    }

    with open(project_root / "comparison_eval_results.json", "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2)

    print("\n" + "=" * 105)
    print(" COMPLETE BENCHMARK COMPARISON TABLE")
    print("=" * 105)
    header = f"{'Metric':<28} | {'formula_1 (Slice 1)':<20} | {'formula_1 (Slice 2)':<20} | {'california_schools':<20} | {'Combined':<15}"
    print(header)
    print("-" * 105)
    
    m1 = all_metrics["formula_1 (Slice 1)"]
    m2 = all_metrics["formula_1 (Slice 2)"]
    m3 = all_metrics["california_schools"]
    mc = all_metrics["Combined"]

    def fmt_pct(num, den):
        return f"{num}/{den} ({num/den*100:.1f}%)" if den > 0 else f"{num} (0.0%)"

    print(f"{'Total Queries':<28} | {m1['total_questions']:<20} | {m2['total_questions']:<20} | {m3['total_questions']:<20} | {mc['total_questions']:<15}")
    print(f"{'Routed to DecoSearch':<28} | {fmt_pct(m1['routed_to_decosearch'], m1['total_questions']):<20} | {fmt_pct(m2['routed_to_decosearch'], m2['total_questions']):<20} | {fmt_pct(m3['routed_to_decosearch'], m3['total_questions']):<20} | {fmt_pct(mc['routed_to_decosearch'], mc['total_questions']):<15}")
    print(f"{'Routed to Spider-Agent':<28} | {fmt_pct(m1['routed_to_spider_agent'], m1['total_questions']):<20} | {fmt_pct(m2['routed_to_spider_agent'], m2['total_questions']):<20} | {fmt_pct(m3['routed_to_spider_agent'], m3['total_questions']):<20} | {fmt_pct(mc['routed_to_spider_agent'], mc['total_questions']):<15}")
    print(f"{'Valid SQLite Execution':<28} | {fmt_pct(m1['decosearch_sql_valid'], m1['decosearch_ex_total_tested']):<20} | {fmt_pct(m2['decosearch_sql_valid'], m2['decosearch_ex_total_tested']):<20} | {fmt_pct(m3['decosearch_sql_valid'], m3['decosearch_ex_total_tested']):<20} | {fmt_pct(mc['decosearch_sql_valid'], mc['decosearch_ex_total_tested']):<15}")
    print(f"{'Execution Accuracy (EX)':<28} | {fmt_pct(m1['decosearch_ex_matches'], m1['decosearch_ex_total_tested']):<20} | {fmt_pct(m2['decosearch_ex_matches'], m2['decosearch_ex_total_tested']):<20} | {fmt_pct(m3['decosearch_ex_matches'], m3['decosearch_ex_total_tested']):<20} | {fmt_pct(mc['decosearch_ex_matches'], mc['decosearch_ex_total_tested']):<15}")
    print(f"{'Avg Pruning Latency':<28} | {str(m1['avg_pruning_time_ms']) + ' ms':<20} | {str(m2['avg_pruning_time_ms']) + ' ms':<20} | {str(m3['avg_pruning_time_ms']) + ' ms':<20} | {str(mc['avg_pruning_time_ms']) + ' ms':<15}")
    print(f"{'Avg SQLite Verification':<28} | {str(m1['avg_decosearch_exec_time_ms']) + ' ms':<20} | {str(m2['avg_decosearch_exec_time_ms']) + ' ms':<20} | {str(m3['avg_decosearch_exec_time_ms']) + ' ms':<20} | {str(mc['avg_decosearch_exec_time_ms']) + ' ms':<15}")
    print("=" * 105)

if __name__ == "__main__":
    main()
