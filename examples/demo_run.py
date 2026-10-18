"""Demonstration of Component 1: Confidence-Gated Pruner (Thesis-Grade Upgrades).

Runs the complete 4-step pipeline:
1. Macro-Retrieval: Parallel Hybrid Search (BM25 + Dense + RRF + Dynamic Knee Cutoff)
2. Graph Topology: FK Expansion (KMB 2-Approximation Steiner Tree with uniform w=1)
2.5 Micro-Retrieval: Intra-Table Column Pruning (Structural Key Immunity & Dynamic Threshold > 0.30)
3. Precision Scoring: Cross-Encoder Re-ranking on Miniaturized Serialization Templates (<512 tokens)
4. Decision Math: Subgraph Margin Calculation (Delta = S1 - S2) & Routing Gate
"""

from pathlib import Path
from confidence_pruner.pipeline import ConfidenceGatedPruner
from confidence_pruner.schema.loader import SchemaLoader
from confidence_pruner.types import RoutingDecision


def print_section(title: str):
    print("\n" + "=" * 85)
    print(f" {title}")
    print("=" * 85)


def run_demo():
    schema_path = Path(__file__).parent / "enterprise_schema.json"
    schema = SchemaLoader.from_json_file(schema_path)
    
    # Initialize with dynamic knee-finding and intra-table column pruning enabled
    pruner = ConfidenceGatedPruner(
        schema=schema,
        use_dynamic_knee=True,
        min_candidates=3,
        max_candidates=20,
        max_bridge_hops=2,
        column_similarity_threshold=0.30,
        variance_threshold=0.18,
        dense_backend="fast",
        cross_encoder_backend="fast",
    )

    test_queries = [
        (
            "Scenario 1: High Subgraph Margin (Single unambiguous join path)",
            "Find the total invoice amounts and renewal dates for all enterprise subscription plans",
        ),
        (
            "Scenario 2: Low Subgraph Margin (Competing join paths / Ambiguity)",
            "Show total customer spend and cancellation details for inactive client accounts",
        ),
        (
            "Scenario 3: Graph Topology Failsafe (KMB Steiner Tree Bridge Injection)",
            "List customer email addresses and the merchandise products they purchased",
        ),
        (
            "Scenario 4: High Confidence Complex Query (DecoSearch Branch B - DAG Decomposition)",
            "Find the name of each plan, the total revenue invoiced for it, and list all active subscriber user names",
        ),
    ]

    for scenario_name, query in test_queries:
        print_section(scenario_name)
        print(f"Query: \"{query}\"\n")
        
        result = pruner.prune(query)

        # Step 1
        print("[Step 1: Macro-Retrieval - Parallel Hybrid Search with Dynamic Knee Cutoff]")
        print(f"  Fused Candidates (RRF): {', '.join(result.execution_metadata['step1_fused_candidates'])}")
        knee_meta = result.execution_metadata.get("step1_knee_cutoff_metadata", {})
        print(f"  Dynamic Knee Cutoff: Truncated at index {knee_meta.get('knee_index')} via rule '{knee_meta.get('method')}'")
        print(f"  Latency: {result.execution_metadata['step1_hybrid_search_ms']} ms")

        # Step 2
        print("\n[Step 2: Graph Topology - FK Expansion via KMB Steiner Tree (w=1)]")
        if result.bridge_tables:
            print(f"  Injected Bridge Tables: {', '.join(result.bridge_tables)}")
            for b in result.bridge_tables:
                print(f"    - {b}: {result.detailed_scores[b].injected_reason}")
        else:
            print("  Candidate tables already form a connected join graph (0 bridge tables needed).")
        print(f"  Latency: {result.execution_metadata['step2_fk_expansion_ms']} ms")

        # Step 2.5
        print("\n[Step 2.5: Micro-Retrieval - Intra-Table Column Pruning]")
        print("  Structural Key Immunity: PK and FK columns are 100% immune from pruning.")
        for t_name in result.selected_tables[:3]:
            col_res = result.column_pruning.get(t_name)
            if col_res:
                print(f"  - Table [{t_name}]:")
                print(f"      Immune Keys: PK=[{', '.join(col_res.primary_keys)}], FK=[{len(col_res.foreign_keys)} edges]")
                print(f"      Retained Relevant Columns: {len(col_res.relevant_columns)} kept, {len(col_res.pruned_columns)} stripped")
                print(f"      Miniaturized Template:\n        \"{col_res.miniaturized_text}\"")
        print(f"  Latency: {result.execution_metadata['step2_5_column_pruning_ms']} ms")

        # Step 3
        print("\n[Step 3: Precision Scoring - Cross-Encoder on Miniaturized Templates]")
        for t in result.selected_tables[:6]:
            sc = result.table_scores.get(t, 0.0)
            is_b = " (FK Bridge)" if t in result.bridge_tables else ""
            print(f"  - {t:<22} score: {sc:.4f}{is_b}")
        print(f"  Latency: {result.execution_metadata['step3_cross_encoder_ms']} ms")

        # Step 4
        print("\n[Step 4: Decision Math - Subgraph Margin (Delta = S1 - S2) & Routing Gate]")
        print(f"  Candidate Subgraphs Found: {len(result.clusters)}")
        for idx, c in enumerate(result.clusters, 1):
            print(f"    Cluster {idx}: {c.join_path_summary} -> Aggregate Score: {c.aggregate_score:.4f}")
        
        print(f"\n  Exact Subgraph Margin (Delta = S1 - S2): {result.margin:.4f}")
        print(f"  Decision Threshold (tau):                0.1800")
        
        if result.routing_decision == RoutingDecision.DECO_SEARCH:
            print(f"\n  >>> ROUTING DECISION: \033[92m[{result.routing_decision.value}]\033[0m")
        else:
            print(f"\n  >>> ROUTING DECISION: \033[93m[{result.routing_decision.value}]\033[0m")
            
        print(f"  Reason: {result.routing_reason}")
        print(f"\n  Component 1 Latency: {result.execution_metadata['total_pipeline_ms']} ms")

        # Component 2: DecoSearch Execution (if routed to DecoSearch)
        if result.routing_decision == RoutingDecision.DECO_SEARCH:
            sqlite_db = Path(__file__).parent / "enterprise.sqlite"
            if sqlite_db.exists():
                print("\n  [Component 2: DecoSearch Execution Layer]")
                from decosearch.pipeline import DecoSearchPipeline
                deco_pipe = DecoSearchPipeline(db_path=str(sqlite_db))
                deco_res = deco_pipe.run(
                    question=query,
                    schema=schema,
                    pruning_result=result,
                )
                print(f"  Branch Selected: {deco_res.branch_used.value}")
                print(f"  LLM Judger Decision: needs_decomposition={deco_res.judger_result.needs_decomposition}")
                print(f"  Generated SQL:\n    \033[96m{deco_res.generated_sql}\033[0m")
                if deco_res.execution_result and deco_res.execution_result.success:
                    print(f"  Local SQLite Verification: \033[92mPASSED\033[0m in {deco_res.execution_result.execution_time_ms} ms")
                    print(f"  Active Result Set: {deco_res.execution_result.row_count} rows returned")
                    for row in deco_res.execution_result.rows[:3]:
                        print(f"    -> {row}")
                else:
                    err = deco_res.execution_result.error_message if deco_res.execution_result else "Execution error"
                    print(f"  Local SQLite Verification: \033[91mFAILED\033[0m ({err})")
                    if deco_res.escalate_to_spider_agent:
                        print(f"  Escalating to Spider-Agent. Locked tables: {deco_res.locked_subgraph_tables}")

        print("-" * 85)


if __name__ == "__main__":
    run_demo()

