"""Unit tests for DecoSearchPipeline logic, routing, triage, and refinement cap."""

import json
import os
import sqlite3
import tempfile
import pytest

from confidence_pruner.schema.models import ColumnMetadata, DatabaseSchema, ForeignKeyRelation, TableMetadata
from confidence_pruner.types import ColumnPruningResult, PruningResult, RoutingDecision, SubgraphCluster
from decosearch.client import GroqClientWrapper
from decosearch.executor import SQLiteExecutor
from decosearch.pipeline import DecoSearchPipeline
from decosearch.types import BranchUsed, QueryComplexity


@pytest.fixture
def test_db_and_schema():
    fd, path = tempfile.mkstemp(suffix=".sqlite")
    os.close(fd)

    conn = sqlite3.connect(path)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE drivers (
            driver_id INTEGER PRIMARY KEY,
            driver_name TEXT,
            nationality TEXT
        );
    """)
    cur.execute("""
        CREATE TABLE races (
            race_id INTEGER PRIMARY KEY,
            race_name TEXT,
            driver_id INTEGER,
            accidents INTEGER,
            FOREIGN KEY (driver_id) REFERENCES drivers(driver_id)
        );
    """)
    cur.executemany(
        "INSERT INTO drivers VALUES (?, ?, ?);",
        [
            (1, "Lewis Hamilton", "British"),
            (2, "Max Verstappen", "Dutch"),
        ],
    )
    cur.executemany(
        "INSERT INTO races VALUES (?, ?, ?, ?);",
        [
            (101, "Canadian Grand Prix", 1, 2),
            (102, "Canadian Grand Prix", 2, 4),
        ],
    )
    conn.commit()
    cur.close()
    conn.close()

    schema = DatabaseSchema(
        db_id="formula_1",
        tables={
            "drivers": TableMetadata(
                name="drivers",
                columns=[
                    ColumnMetadata(name="driver_id", data_type="INTEGER", is_primary_key=True),
                    ColumnMetadata(name="driver_name", data_type="TEXT"),
                    ColumnMetadata(name="nationality", data_type="TEXT"),
                ],
            ),
            "races": TableMetadata(
                name="races",
                columns=[
                    ColumnMetadata(name="race_id", data_type="INTEGER", is_primary_key=True),
                    ColumnMetadata(name="race_name", data_type="TEXT"),
                    ColumnMetadata(name="driver_id", data_type="INTEGER"),
                    ColumnMetadata(name="accidents", data_type="INTEGER"),
                ],
            ),
        },
        foreign_keys=[
            ForeignKeyRelation(
                from_table="races",
                from_column="driver_id",
                to_table="drivers",
                to_column="driver_id",
            )
        ],
    )

    yield path, schema

    if os.path.exists(path):
        os.remove(path)


class MockGroqClient(GroqClientWrapper):
    """Customizable mock Groq client for deterministic pipeline unit tests."""

    def __init__(self, judger_decomp=False, branch_a_sql="SELECT 1;", branch_b_sql="SELECT 1;"):
        super().__init__(offline_mode=True)
        self.judger_decomp = judger_decomp
        self.branch_a_sql = branch_a_sql
        self.branch_b_sql = branch_b_sql
        self.calls = []

    def complete(self, prompt: str, **kwargs) -> str:
        self.calls.append(prompt)
        prompt_lower = prompt.lower()

        if "needs to be decomposed" in prompt_lower or "strategy: prefer direct sql" in prompt_lower:
            return json.dumps({
                "needs_decomposition": self.judger_decomp,
                "reasoning": "Mock judger decision.",
            })
        elif "decomposition planner prompt" in prompt_lower or "mandatory identifier passing" in prompt_lower:
            return json.dumps({
                "nodes": [
                    {"id": 1, "question": "Filter Canadian Grand Prix races"},
                    {"id": 0, "question": "Find driver with highest accidents in @[1]"},
                ],
                "edges": [[0, 1]],
            })
        elif "convert the following structured dag" in prompt_lower:
            return json.dumps({
                "SQL": self.branch_b_sql,
                "chain_of_thought_reasoning": "Mock DAG SQL generation.",
            })
        elif "sql refiner prompt" in prompt_lower or "failure traceback & history" in prompt_lower:
            # SQL refiner response
            return json.dumps({
                "SQL": self.branch_b_sql,
                "chain_of_thought_reasoning": "Mock SQL repair.",
            })
        else:
            # Default to Branch A generator
            return json.dumps({
                "SQL": self.branch_a_sql,
                "chain_of_thought_reasoning": "Mock Branch A generation.",
            })


def test_pipeline_simple_branch_a_pass(test_db_and_schema):
    db_path, schema = test_db_and_schema
    mock_client = MockGroqClient(
        judger_decomp=False,
        branch_a_sql="SELECT driver_name FROM drivers WHERE driver_id = 1;",
    )

    pipeline = DecoSearchPipeline(db_path=db_path, client=mock_client)
    pruning_res = PruningResult(
        query="What is the name of driver 1?",
        selected_tables=["drivers"],
        margin=0.9,
        routing_decision=RoutingDecision.DECO_SEARCH,
        routing_reason="High margin",
        primary_subgraph=SubgraphCluster(cluster_id="S_1", tables=["drivers"], aggregate_score=0.9),
    )

    res = pipeline.run("What is the name of driver 1?", schema, pruning_res)

    assert res.branch_used == BranchUsed.BRANCH_A_DIRECT
    assert res.judger_result.complexity == QueryComplexity.SIMPLE
    assert res.branch_a_attempted is True
    assert res.branch_a_error is None
    assert res.execution_result.success is True
    assert res.execution_result.rows == [("Lewis Hamilton",)]
    assert res.generated_sql == res.execution_result.executed_sql
    assert res.escalate_to_spider_agent is False


def test_pipeline_branch_a_fail_escalates_to_branch_b(test_db_and_schema):
    """When Branch A fails SQLite verification, triage rule says ZERO direct retries, immediately escalate to Branch B."""
    db_path, schema = test_db_and_schema
    mock_client = MockGroqClient(
        judger_decomp=False,
        branch_a_sql="SELECT bad_col FROM drivers;",  # Causes sqlite3.OperationalError!
        branch_b_sql="SELECT driver_name FROM drivers WHERE nationality = 'British';",
    )

    pipeline = DecoSearchPipeline(db_path=db_path, client=mock_client)
    pruning_res = PruningResult(
        query="Find British drivers",
        selected_tables=["drivers"],
        margin=0.8,
        routing_decision=RoutingDecision.DECO_SEARCH,
        routing_reason="High margin",
        primary_subgraph=SubgraphCluster(cluster_id="S_1", tables=["drivers"], aggregate_score=0.8),
    )

    res = pipeline.run("Find British drivers", schema, pruning_res)

    # Must escalate to Branch B
    assert res.branch_used == BranchUsed.BRANCH_B_DAG
    assert res.branch_a_attempted is True
    assert res.branch_a_error is not None
    assert "no such column" in res.branch_a_error.lower()
    assert res.execution_result.success is True
    assert res.execution_result.rows == [("Lewis Hamilton",)]
    assert res.escalate_to_spider_agent is False


def test_pipeline_complex_direct_to_branch_b(test_db_and_schema):
    db_path, schema = test_db_and_schema
    mock_client = MockGroqClient(
        judger_decomp=True,  # Judger flags as complex
        branch_b_sql="SELECT driver_name, MAX(accidents) FROM races JOIN drivers ON races.driver_id = drivers.driver_id GROUP BY races.driver_id;",
    )

    pipeline = DecoSearchPipeline(db_path=db_path, client=mock_client)
    pruning_res = PruningResult(
        query="Which driver had the highest number of accidents in Canadian Grand Prix?",
        selected_tables=["drivers", "races"],
        margin=0.7,
        routing_decision=RoutingDecision.DECO_SEARCH,
        routing_reason="Complex logic",
        primary_subgraph=SubgraphCluster(cluster_id="S_1", tables=["drivers", "races"], aggregate_score=0.7),
    )

    res = pipeline.run(
        "Which driver had the highest number of accidents in Canadian Grand Prix?",
        schema,
        pruning_res,
    )

    assert res.branch_used == BranchUsed.BRANCH_B_DAG
    assert res.judger_result.complexity == QueryComplexity.COMPLEX
    assert res.branch_a_attempted is False  # Never attempted Branch A!
    assert res.execution_result.success is True
    assert res.dag_graph is not None
    assert len(res.dag_graph.nodes) >= 2


def test_pipeline_refiner_budget_cap_escalates_to_spider_agent(test_db_and_schema):
    """When SQL execution fails repeatedly, refiner must cap at 2 attempts and escalate to Spider-Agent with locked subgraph."""
    db_path, schema = test_db_and_schema
    # Always returns an invalid query that throws sqlite3.OperationalError
    mock_client = MockGroqClient(
        judger_decomp=True,
        branch_b_sql="SELECT non_existent_column FROM races;",
    )

    pipeline = DecoSearchPipeline(db_path=db_path, client=mock_client, max_refinement_budget=3)
    pruning_res = PruningResult(
        query="Complex invalid request",
        selected_tables=["drivers", "races"],
        margin=0.6,
        routing_decision=RoutingDecision.DECO_SEARCH,
        routing_reason="Requires deep join",
        primary_subgraph=SubgraphCluster(cluster_id="S_1", tables=["drivers", "races"], aggregate_score=0.6),
    )

    res = pipeline.run("Complex invalid request", schema, pruning_res)

    assert res.branch_used == BranchUsed.BRANCH_B_DAG
    # Strict cap of 3 refinement iterations
    assert res.refinement_iterations == 3
    assert len(res.refinement_history) == 3
    assert res.execution_result.success is False
    assert res.generated_sql == res.execution_result.executed_sql
    assert res.escalate_to_spider_agent is True
    assert "Execution failed after maximum 3 refinement attempts" in res.escalation_reason
    # Locked subgraph must be preserved without re-retrieval
    assert res.locked_subgraph_tables == ["drivers", "races"]
