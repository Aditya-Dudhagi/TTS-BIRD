"""End-to-end integration tests for ConfidenceGatedPruner pipeline."""

from pathlib import Path
from confidence_pruner.pipeline import ConfidenceGatedPruner
from confidence_pruner.schema.loader import SchemaLoader
from confidence_pruner.types import RoutingDecision


def test_end_to_end_pruner_confident_query():
    schema_path = Path(__file__).parent.parent / "examples" / "enterprise_schema.json"
    schema = SchemaLoader.from_json_file(schema_path)

    pruner = ConfidenceGatedPruner(
        schema=schema,
        dense_backend="fast",
        cross_encoder_backend="fast",
        variance_threshold=0.18,
    )

    query = "Find all product skus and base prices in category department"
    result = pruner.prune(query)

    assert result.query == query
    assert len(result.selected_tables) > 0
    assert "products" in result.selected_tables
    assert "categories" in result.selected_tables
    assert result.routing_decision == RoutingDecision.DECO_SEARCH
    assert result.pruned_ddl != ""
    assert "CREATE TABLE products" in result.pruned_ddl
    assert "CREATE TABLE categories" in result.pruned_ddl
    assert "step1_hybrid_search_ms" in result.execution_metadata
    assert "step4_variance_gate_ms" in result.execution_metadata


def test_end_to_end_pruner_bridge_table_injection():
    schema_path = Path(__file__).parent.parent / "examples" / "enterprise_schema.json"
    schema = SchemaLoader.from_json_file(schema_path)

    pruner = ConfidenceGatedPruner(
        schema=schema,
        dense_backend="fast",
        cross_encoder_backend="fast",
    )

    # Query connects 'users' and 'products'
    query = "List customer names who purchased merchandise products"
    result = pruner.prune(query)

    # Bridge tables orders and/or order_items should be discovered and expanded
    all_tables = set(result.selected_tables).union(result.bridge_tables)
    assert "users" in all_tables
    assert "products" in all_tables
    # Check that bridging tables are injected
    assert "orders" in all_tables or "order_items" in all_tables
