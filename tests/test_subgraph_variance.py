"""Tests for Step 4: Subgraph Clustering and Subgraph Variance Gate."""

from pathlib import Path
from confidence_pruner.gate.variance_gate import SubgraphVarianceGate
from confidence_pruner.graph.subgraphs import SubgraphClusterExtractor
from confidence_pruner.schema.loader import SchemaLoader
from confidence_pruner.types import RoutingDecision, SubgraphCluster


def test_subgraph_variance_high_confidence_routes_to_deco_search():
    gate = SubgraphVarianceGate(variance_threshold=0.18, min_confidence_floor=0.35)

    c1 = SubgraphCluster(
        cluster_id="c1",
        tables=["users", "user_payments"],
        edges=[("users", "user_payments")],
        aggregate_score=0.92,
        join_path_summary="users <-> user_payments",
    )
    c2 = SubgraphCluster(
        cluster_id="c2",
        tables=["categories", "products"],
        edges=[("categories", "products")],
        aggregate_score=0.45,
        join_path_summary="categories <-> products",
    )

    decision, reason, gap, var, primary, runner_up = gate.evaluate([c1, c2])

    assert decision == RoutingDecision.DECO_SEARCH
    assert gap == 0.47
    assert primary.cluster_id == "c1"
    assert "High Subgraph Variance" in reason


def test_subgraph_variance_low_confidence_routes_to_spider_agent():
    gate = SubgraphVarianceGate(variance_threshold=0.18, min_confidence_floor=0.35)

    # Competing paths with nearly identical scores (e.g. user_payments vs user_subscriptions)
    c1 = SubgraphCluster(
        cluster_id="c1",
        tables=["users", "user_payments"],
        edges=[("users", "user_payments")],
        aggregate_score=0.86,
        join_path_summary="users <-> user_payments",
    )
    c2 = SubgraphCluster(
        cluster_id="c2",
        tables=["users", "user_subscriptions"],
        edges=[("users", "user_subscriptions")],
        aggregate_score=0.83,
        join_path_summary="users <-> user_subscriptions",
    )

    decision, reason, gap, var, primary, runner_up = gate.evaluate([c1, c2])

    assert decision == RoutingDecision.SPIDER_AGENT
    assert gap == 0.03
    assert gap < 0.18
    assert "Low Subgraph Variance / Ambiguity detected" in reason
    assert "Freezing SQL generation" in reason


def test_subgraph_variance_low_floor_routes_to_spider_agent():
    gate = SubgraphVarianceGate(variance_threshold=0.18, min_confidence_floor=0.35)

    c1 = SubgraphCluster(
        cluster_id="c1",
        tables=["support_agents"],
        aggregate_score=0.20,  # Below 0.35 floor
        join_path_summary="support_agents",
    )

    decision, reason, gap, var, primary, runner_up = gate.evaluate([c1])
    assert decision == RoutingDecision.SPIDER_AGENT
    assert "below minimum confidence floor" in reason


def test_subgraph_cluster_extractor_hub_decomposition():
    schema_path = Path(__file__).parent.parent / "examples" / "enterprise_schema.json"
    schema = SchemaLoader.from_json_file(schema_path)
    extractor = SubgraphClusterExtractor(schema)

    # users connects to user_payments and user_subscriptions
    candidate_tables = ["users", "user_payments", "user_subscriptions"]
    table_scores = {
        "users": 0.90,
        "user_payments": 0.85,
        "user_subscriptions": 0.84,
    }

    clusters = extractor.extract_clusters(candidate_tables, table_scores)
    # Must decompose into competing join paths around hub 'users'
    assert len(clusters) == 2
    summaries = [c.join_path_summary for c in clusters]
    assert any("user_payments" in s for s in summaries)
    assert any("user_subscriptions" in s for s in summaries)
