"""Tests for Step 2.5: Intra-Table Column Pruning and Structural Key Immunity."""

from pathlib import Path
from confidence_pruner.pruning.column_pruner import ColumnPruner
from confidence_pruner.schema.loader import SchemaLoader


def test_structural_immunity_for_keys():
    schema_path = Path(__file__).parent.parent / "examples" / "enterprise_schema.json"
    schema = SchemaLoader.from_json_file(schema_path)
    pruner = ColumnPruner(schema, similarity_threshold=0.30)

    # In user_payments, payment_id is PK, user_id is FK, payment_method_id is FK
    # Query mentions nothing about keys
    query = "What is the total money spent?"
    res = pruner.prune_table_columns(query, "user_payments")

    # Primary key must be immune
    assert "payment_id" in res.primary_keys
    # Foreign keys must be immune
    assert any("user_id" in fk for fk in res.foreign_keys)
    assert any("payment_method_id" in fk for fk in res.foreign_keys)

    # Keys must never appear in pruned_columns
    assert "payment_id" not in res.pruned_columns
    assert "user_id" not in res.pruned_columns
    assert "payment_method_id" not in res.pruned_columns


def test_dynamic_column_threshold_and_miniaturized_template():
    schema_path = Path(__file__).parent.parent / "examples" / "enterprise_schema.json"
    schema = SchemaLoader.from_json_file(schema_path)
    pruner = ColumnPruner(schema, similarity_threshold=0.30)

    # Query asking specifically about phone number and billing address in user_profiles
    query = "Find customer billing address and phone number"
    res = pruner.prune_table_columns(query, "user_profiles")

    # Relevant non-key columns must pass threshold
    relevant_names = [c.split()[0] for c in res.relevant_columns]
    assert "phone_number" in relevant_names
    assert "billing_address" in relevant_names

    # Irrelevant columns like country should be pruned if below threshold
    # Verify miniaturized template formatting
    template = res.miniaturized_text
    assert "Table: [user_profiles]" in template
    assert "PK: [profile_id]" in template
    assert "FK:" in template
    assert "user_id" in template
    assert "Relevant Columns:" in template
    assert "billing_address" in template


def test_prune_all_candidate_tables():
    schema_path = Path(__file__).parent.parent / "examples" / "enterprise_schema.json"
    schema = SchemaLoader.from_json_file(schema_path)
    pruner = ColumnPruner(schema, similarity_threshold=0.30)

    tables = ["users", "user_payments", "invoices"]
    results = pruner.prune_all("Find paid invoice totals for enterprise clients", tables)

    assert len(results) == 3
    for t_name in tables:
        assert t_name in results
        assert results[t_name].miniaturized_text.startswith(f"Table: [{t_name}]")
        assert len(results[t_name].primary_keys) > 0
