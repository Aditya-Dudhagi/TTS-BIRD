"""Unit tests for SQLiteExecutor and SQL sanitization."""

import os
import sqlite3
import tempfile
import pytest

from decosearch.executor import SQLiteExecutor, sanitize_sql


@pytest.fixture
def temp_sqlite_db():
    """Creates a temporary SQLite database with benchmark sample data."""
    fd, path = tempfile.mkstemp(suffix=".sqlite")
    os.close(fd)

    conn = sqlite3.connect(path)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE customers (
            customer_id INTEGER PRIMARY KEY,
            name TEXT,
            country TEXT
        );
    """)
    cur.execute("""
        CREATE TABLE orders (
            order_id INTEGER PRIMARY KEY,
            customer_id INTEGER,
            total_amount REAL,
            FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
        );
    """)
    cur.executemany(
        "INSERT INTO customers VALUES (?, ?, ?);",
        [
            (1, "Alice Smith", "USA"),
            (2, "Bob Jones", "Canada"),
            (3, "Charlie Brown", "USA"),
        ],
    )
    cur.executemany(
        "INSERT INTO orders VALUES (?, ?, ?);",
        [
            (101, 1, 150.0),
            (102, 1, 200.0),
            (103, 2, 50.0),
        ],
    )
    conn.commit()
    cur.close()
    conn.close()

    yield path

    if os.path.exists(path):
        os.remove(path)


def test_sanitize_sql():
    raw_md = "```sql\nSELECT * FROM customers WHERE country = 'USA';\n```"
    assert sanitize_sql(raw_md) == "SELECT * FROM customers WHERE country = 'USA';"

    raw_plain = "   SELECT name FROM customers;   "
    assert sanitize_sql(raw_plain) == "SELECT name FROM customers;"


def test_sqlite_executor_success(temp_sqlite_db):
    executor = SQLiteExecutor(db_path=temp_sqlite_db)
    query = "SELECT customer_id, name FROM customers WHERE country = 'USA' ORDER BY customer_id;"
    result = executor.execute(query)

    assert result.success is True
    assert result.row_count == 2
    assert result.column_names == ["customer_id", "name"]
    assert result.rows == [(1, "Alice Smith"), (3, "Charlie Brown")]
    assert result.error_message is None
    assert result.execution_time_ms >= 0.0
    assert result.executed_sql == query


def test_sqlite_executor_operational_error(temp_sqlite_db):
    executor = SQLiteExecutor(db_path=temp_sqlite_db)
    # Query with non-existent column
    query = "SELECT non_existent_col FROM customers;"
    result = executor.execute(query)

    assert result.success is False
    assert "no such column" in result.error_message.lower()
    assert result.rows == []
    assert result.row_count == 0
    assert result.executed_sql == query


def test_sqlite_executor_syntax_error(temp_sqlite_db):
    executor = SQLiteExecutor(db_path=temp_sqlite_db)
    query = "SELEKT * FORM customers;"
    result = executor.execute(query)

    assert result.success is False
    assert "syntax error" in result.error_message.lower()


def test_sqlite_executor_missing_file():
    executor = SQLiteExecutor(db_path="/path/to/non_existent.sqlite")
    result = executor.execute("SELECT 1;")
    assert result.success is False
    assert "not found" in result.error_message.lower()
