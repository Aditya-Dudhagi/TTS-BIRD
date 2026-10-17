"""Demonstration of Component 1: Confidence-Gated Pruner.

Runs the complete 4-step pipeline:
1. Parallel Hybrid Search (BM25 + Dense + RRF)
2. Foreign Key Expansion (Steiner Tree / Shortest Path Bridge Injection)
3. Cross-Encoder Re-ranking (Calibrated Scoring)
4. Subgraph Variance Calculation (Routing to DecoSearch vs Spider-Agent)
"""

from pathlib import Path
from confidence_pruner.pipeline import ConfidenceGatedPruner
from confidence_pruner.schema.loader import SchemaLoader
from confidence_pruner.types import RoutingDecision


def print_section(title: str):
    print("\n" + "=" * 80)
    print(f" {title}")
    print("=" * 80)


def run_demo():
    schema_path = Path(__file__).parent / "enterprise_schema.json"
    schema = SchemaLoader.from_json_file(schema_path)
    
    pruner = ConfidenceGatedPruner(
        schema=schema,
        top_k_candidates=6,
        max_bridge_hops=2,
        variance_threshold=0.18,
        dense_backend="fast",
        cross_encoder_backend="fast",
    )

    test_queries = [
        (
            "Scenario 1: High Subgraph Variance (Single clear join path)",
            "Find the total invoice amounts and renewal dates for all enterprise subscription plans",
        ),
        (
            "Scenario 2: Low Subgraph Variance (Competing join paths / Ambiguity)",
            "Show total customer spend and cancellation details for inactive client accounts",
        ),
        (
            "Scenario 3: FK Expansion / Bridge Injection (Failsafe)",
            "List customer email addresses and the merchandise products they purchased",
        ),
    ]

    for scenario_name, query in test_queries:
        print_section(scenario_name)
        print(f"Query: \"{query}\"\n")
        
        result = pruner.prune(query)

        print("[Step 1: Hybrid Search]")
        print(f"  Fused Candidates (RRF): {', '.join(result.execution_metadata['step1_fused_candidates'][:6])}")
        print(f"  Latency: {result.execution_metadata['step1_hybrid_search_ms']} ms")

        print("\n[Step 2: Foreign Key Expansion]")
        if result.bridge_tables:
            print(f"  Injected Bridge Tables: {', '.join(result.bridge_tables)}")
            for b in result.bridge_tables:
                print(f"    - {b}: {result.detailed_scores[b].injected_reason}")
        else:
            print("  No bridge injection needed; candidate tables already connected.")
        print(f"  Latency: {result.execution_metadata['step2_fk_expansion_ms']} ms")

        print("\n[Step 3: Cross-Encoder Precision Scoring]")
        for t in result.selected_tables[:6]:
            sc = result.table_scores.get(t, 0.0)
            is_b = " (FK Bridge)" if t in result.bridge_tables else ""
            print(f"  - {t:<22} score: {sc:.4f}{is_b}")
        print(f"  Latency: {result.execution_metadata['step3_cross_encoder_ms']} ms")

        print("\n[Step 4: Subgraph Variance & Routing Gate]")
        print(f"  Candidate Subgraphs Found: {len(result.clusters)}")
        for idx, c in enumerate(result.clusters, 1):
            print(f"    Cluster {idx}: {c.join_path_summary} -> Aggregate Score: {c.aggregate_score:.4f}")
        
        print(f"\n  Confidence Gap:    {result.confidence_gap:.4f}")
        print(f"  Subgraph Variance: {result.subgraph_variance:.4f}")
        
        if result.routing_decision == RoutingDecision.DECO_SEARCH:
            print(f"\n  >>> ROUTING DECISION: \033[92m[{result.routing_decision.value}]\033[0m")
        else:
            print(f"\n  >>> ROUTING DECISION: \033[93m[{result.routing_decision.value}]\033[0m")
            
        print(f"  Reason: {result.routing_reason}")
        print(f"\n  Total Latency: {result.execution_metadata['total_pipeline_ms']} ms")
        print("-" * 80)


if __name__ == "__main__":
    run_demo()
