"""Tests for database schema models and loaders."""

from pathlib import Path
from confidence_pruner.schema.loader import SchemaLoader
from confidence_pruner.schema.models import (
    ColumnMetadata,
    DatabaseSchema,
    ForeignKeyRelation,
    TableMetadata,
)


def test_schema_models_basic():
    col1 = ColumnMetadata(name="id", data_type="INTEGER", is_primary_key=True)
    col2 = ColumnMetadata(name="user_name", data_type="VARCHAR(50)")
    table = TableMetadata(name="users", columns=[col1, col2])

    assert table.name == "users"
    assert table.primary_keys == ["id"]
    assert table.column_names == ["id", "user_name"]
    assert "users" in table.to_ddl()
    assert "PRIMARY KEY" in table.to_ddl()


def test_schema_loader_enterprise():
    schema_path = Path(__file__).parent.parent / "examples" / "enterprise_schema.json"
    schema = SchemaLoader.from_json_file(schema_path)

    assert schema.db_id == "enterprise_crm_erp"
    assert "users" in schema.tables
    assert "user_payments" in schema.tables
    assert "invoices" in schema.tables
    assert len(schema.foreign_keys) > 10

    # Test FK neighbor lookup
    neighbors = schema.get_fk_neighbors("users")
    neighbor_names = [n for n, _ in neighbors]
    assert "user_profiles" in neighbor_names
    assert "user_payments" in neighbor_names
    assert "orders" in neighbor_names


def test_schema_loader_spider_format():
    spider_dict = {
        "db_id": "spider_test",
        "table_names_original": ["department", "instructor"],
        "column_names_original": [
            [-1, "*"],
            [0, "dept_name"],
            [0, "building"],
            [1, "ID"],
            [1, "name"],
            [1, "dept_name"],
        ],
        "column_types": ["text", "text", "text", "number", "text", "text"],
        "primary_keys": [1, 3],
        "foreign_keys": [[5, 1]],
    }
    schema = SchemaLoader.from_dict(spider_dict)
    assert schema.db_id == "spider_test"
    assert "department" in schema.tables
    assert "instructor" in schema.tables
    assert len(schema.foreign_keys) == 1
    assert schema.foreign_keys[0].from_table == "instructor"
    assert schema.foreign_keys[0].to_table == "department"


def test_filter_schema_and_ddl():
    schema_path = Path(__file__).parent.parent / "examples" / "enterprise_schema.json"
    schema = SchemaLoader.from_json_file(schema_path)

    pruned = schema.filter_schema(["users", "user_payments"])
    assert len(pruned.tables) == 2
    assert "users" in pruned.tables
    assert "user_payments" in pruned.tables
    assert "products" not in pruned.tables
    
    ddl = pruned.to_ddl()
    assert "CREATE TABLE users" in ddl
    assert "CREATE TABLE user_payments" in ddl
    assert "FOREIGN KEY (user_id) REFERENCES users(user_id)" in ddl
