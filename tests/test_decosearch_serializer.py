"""Unit tests for SQLiteDDLSerializer."""

import pytest
from confidence_pruner.schema.models import ColumnMetadata, DatabaseSchema, ForeignKeyRelation, TableMetadata
from confidence_pruner.types import ColumnPruningResult, PruningResult, RoutingDecision, SubgraphCluster
from decosearch.prompts.ddl_serializer import SQLiteDDLSerializer


@pytest.fixture
def sample_schema():
    return DatabaseSchema(
        db_id="sample_db",
        tables={
            "customers": TableMetadata(
                name="customers",
                columns=[
                    ColumnMetadata(name="customer_id", data_type="INTEGER", is_primary_key=True),
                    ColumnMetadata(name="name", data_type="TEXT"),
                    ColumnMetadata(name="unused_col_a", data_type="TEXT"),
                    ColumnMetadata(name="unused_col_b", data_type="REAL"),
                ],
            ),
            "orders": TableMetadata(
                name="orders",
                columns=[
                    ColumnMetadata(name="order_id", data_type="INTEGER", is_primary_key=True),
                    ColumnMetadata(name="customer_id", data_type="INTEGER"),
                    ColumnMetadata(name="total_amount", data_type="REAL"),
                    ColumnMetadata(name="internal_tracking_hash", data_type="TEXT"),
                ],
            ),
            "unrelated_table": TableMetadata(
                name="unrelated_table",
                columns=[
                    ColumnMetadata(name="id", data_type="INTEGER", is_primary_key=True),
                ],
            ),
        },
        foreign_keys=[
            ForeignKeyRelation(
                from_table="orders",
                from_column="customer_id",
                to_table="customers",
                to_column="customer_id",
            )
        ],
    )


def test_ddl_serializer_omits_pruned_columns_and_unrelated_tables(sample_schema):
    pruning_result = PruningResult(
        query="List customer names with orders > 100",
        selected_tables=["customers", "orders"],
        margin=0.85,
        routing_decision=RoutingDecision.DECO_SEARCH,
        routing_reason="High margin",
        primary_subgraph=SubgraphCluster(cluster_id="S_1", tables=["customers", "orders"], aggregate_score=0.9),
        column_pruning={
            "customers": ColumnPruningResult(
                table_name="customers",
                primary_keys=["customer_id"],
                foreign_keys=[],
                relevant_columns=["name (score=0.88)"],
                pruned_columns=["unused_col_a", "unused_col_b"],
                serialization_template="customers(customer_id, name)",
            ),
            "orders": ColumnPruningResult(
                table_name="orders",
                primary_keys=["order_id"],
                foreign_keys=["customer_id -> customers.customer_id"],
                relevant_columns=["total_amount (score=0.92)"],
                pruned_columns=["internal_tracking_hash"],
                serialization_template="orders(order_id, customer_id, total_amount)",
            ),
        },
    )

    ddl = SQLiteDDLSerializer.serialize_pruned_subgraph(
        schema=sample_schema,
        pruning_result=pruning_result,
        evidence="Active customers only",
    )

    # Surviving columns present
    assert "CREATE TABLE customers" in ddl
    assert "customer_id INTEGER PRIMARY KEY" in ddl
    assert "name TEXT" in ddl
    assert "CREATE TABLE orders" in ddl
    assert "order_id INTEGER PRIMARY KEY" in ddl
    assert "customer_id INTEGER" in ddl
    assert "total_amount REAL" in ddl

    # Pruned columns strictly omitted!
    assert "unused_col_a" not in ddl
    assert "unused_col_b" not in ddl
    assert "internal_tracking_hash" not in ddl

    # Unrelated tables strictly omitted!
    assert "unrelated_table" not in ddl

    # Foreign key preserved
    assert "orders.customer_id REFERENCES customers(customer_id)" in ddl

    # Evidence hint included
    assert "Active customers only" in ddl
