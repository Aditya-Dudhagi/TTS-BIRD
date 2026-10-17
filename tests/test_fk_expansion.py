"""Tests for Step 2: Foreign Key (FK) Expansion and Bridge Table Injection."""

from pathlib import Path
from confidence_pruner.graph.fk_graph import SchemaFKGraph
from confidence_pruner.schema.loader import SchemaLoader


def test_shortest_join_path():
    schema_path = Path(__file__).parent.parent / "examples" / "enterprise_schema.json"
    schema = SchemaLoader.from_json_file(schema_path)
    fk_graph = SchemaFKGraph(schema)

    # Shortest path between users and products: users -> orders -> order_items -> products
    path = fk_graph.find_shortest_join_path("users", "products")
    assert path is not None
    assert path == ["users", "orders", "order_items", "products"]

    # Direct neighbors: users -> user_payments
    direct_path = fk_graph.find_shortest_join_path("users", "user_payments")
    assert direct_path == ["users", "user_payments"]


def test_bridge_table_injection_prevents_fractured_schema():
    schema_path = Path(__file__).parent.parent / "examples" / "enterprise_schema.json"
    schema = SchemaLoader.from_json_file(schema_path)
    fk_graph = SchemaFKGraph(schema)

    # Candidate tables retrieved from Step 1 are only 'users' and 'products'
    # In an unexpanded system, this would cause a fractured schema (0% SQL accuracy).
    candidates = ["users", "products"]
    result = fk_graph.expand_candidates(candidates, max_bridge_hops=2)

    # Bridge tables must be automatically injected
    assert "orders" in result.injected_bridge_tables
    assert "order_items" in result.injected_bridge_tables
    assert "orders" in result.expanded_tables
    assert "order_items" in result.expanded_tables

    # Verify bridge reason was logged
    assert "orders" in result.bridge_reasons
    assert "FK join bridge" in result.bridge_reasons["orders"]
