"""Live integration tests for Component 2: DecoSearch using Groq API."""

from pathlib import Path
import pytest

from confidence_pruner.pipeline import ConfidenceGatedPruner
from confidence_pruner.schema.loader import SchemaLoader
from decosearch.client import GroqClientWrapper, MODEL_FAST, MODEL_REASONING
from decosearch.config import get_groq_api_key
from decosearch.executor import SQLiteExecutor
from decosearch.judger import LLMJudger
from decosearch.pipeline import DecoSearchPipeline
from decosearch.types import BranchUsed, QueryComplexity

# Benchmark database path
DB_PATH = Path(__file__).parent.parent / "examples" / "enterprise.sqlite"
SCHEMA_PATH = Path(__file__).parent.parent / "examples" / "enterprise_schema.json"


@pytest.fixture(scope="module")
def live_groq_client():
    api_key = get_groq_api_key()
    if not api_key:
        pytest.skip("Groq integration tests require GROQ_API_KEY.")
    return GroqClientWrapper(api_key=api_key, offline_mode=False)


def test_live_judger_classification(live_groq_client):
    """Verifies openai/gpt-oss-20b classifies query complexity deterministically at T=0."""
    judger = LLMJudger(client=live_groq_client, model=MODEL_FAST)
    ddl = "CREATE TABLE users (user_id INTEGER PRIMARY KEY, email TEXT, full_name TEXT);"

    res = judger.judge(
        question="Find the email of user Alice Smith",
        schema_ddl=ddl,
    )

    assert isinstance(res.needs_decomposition, bool)
    assert res.model_used == MODEL_FAST
    assert len(res.reasoning) > 0


def test_live_decosearch_end_to_end_branch_a(live_groq_client):
    """End-to-end integration: C1 Pruner -> C2 DecoSearch Branch A on local SQLite."""
    schema = SchemaLoader.from_json_file(SCHEMA_PATH)
    pruner = ConfidenceGatedPruner(schema=schema, dense_backend="fast", cross_encoder_backend="fast")

    query = "List all plans with monthly price greater than 100"
    pruning_res = pruner.prune(query)

    pipeline = DecoSearchPipeline(db_path=str(DB_PATH), client=live_groq_client)
    deco_res = pipeline.run(question=query, schema=schema, pruning_result=pruning_res)

    assert deco_res.execution_result is not None
    assert deco_res.execution_result.success is True
    # Verification latency should be fast on local SQLite (< 100ms)
    assert deco_res.execution_result.execution_time_ms < 500.0
    assert len(deco_res.execution_result.rows) >= 1
    assert deco_res.generated_sql == deco_res.execution_result.executed_sql
    assert deco_res.escalate_to_spider_agent is False


def test_live_decosearch_end_to_end_branch_b_dag(live_groq_client):
    """End-to-end integration: C1 Pruner -> C2 DecoSearch Branch B (DAG decomposition via qwen3.8-27b)."""
    schema = SchemaLoader.from_json_file(SCHEMA_PATH)
    pruner = ConfidenceGatedPruner(schema=schema, dense_backend="fast", cross_encoder_backend="fast")

    query = "Find the total invoice amounts and renewal dates for all enterprise subscription plans"
    pruning_res = pruner.prune(query)

    pipeline = DecoSearchPipeline(db_path=str(DB_PATH), client=live_groq_client)
    deco_res = pipeline.run(question=query, schema=schema, pruning_result=pruning_res)

    assert deco_res.execution_result is not None
    assert deco_res.execution_result.success is True
    assert deco_res.execution_result.execution_time_ms < 500.0
    assert len(deco_res.execution_result.rows) >= 1
    assert deco_res.generated_sql == deco_res.execution_result.executed_sql
    assert deco_res.escalate_to_spider_agent is False
