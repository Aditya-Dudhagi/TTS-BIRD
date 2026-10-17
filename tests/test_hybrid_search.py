"""Tests for Step 1: Parallel Hybrid Search (BM25 + Dense + RRF)."""

from pathlib import Path
from confidence_pruner.schema.loader import SchemaLoader
from confidence_pruner.search.bm25_retriever import BM25SchemaRetriever, tokenize_identifier
from confidence_pruner.search.dense_retriever import FastSemanticDenseRetriever
from confidence_pruner.search.hybrid_fusion import ReciprocalRankFusion


def test_tokenize_identifier():
    assert tokenize_identifier("client_id") == ["client", "id"]
    assert tokenize_identifier("userPayments") == ["user", "payments"]
    assert tokenize_identifier("total_invoiced_amount") == ["total", "invoiced", "amount"]


def test_bm25_retrieval_exact_keyword():
    schema_path = Path(__file__).parent.parent / "examples" / "enterprise_schema.json"
    schema = SchemaLoader.from_json_file(schema_path)
    bm25 = BM25SchemaRetriever(schema)

    # Search for specific column keyword
    results = bm25.retrieve("phone_number and billing_address", top_k=3)
    top_table = results[0][0]
    assert top_table == "user_profiles"

    # Search for client_id keyword
    results = bm25.retrieve("client_id", top_k=3)
    retrieved_tables = [r[0] for r in results]
    assert "users" in retrieved_tables


def test_dense_semantic_retrieval():
    schema_path = Path(__file__).parent.parent / "examples" / "enterprise_schema.json"
    schema = SchemaLoader.from_json_file(schema_path)
    dense = FastSemanticDenseRetriever(schema)

    # Semantic synonym: "churn" -> "customer_churn_logs"
    results = dense.retrieve("customer churn attrition exit surveys", top_k=3)
    retrieved_tables = [r[0] for r in results]
    assert "customer_churn_logs" in retrieved_tables


def test_reciprocal_rank_fusion():
    sparse_res = [
        ("table_a", 5.2, 1),
        ("table_b", 4.1, 2),
        ("table_c", 2.0, 3),
    ]
    dense_res = [
        ("table_b", 0.95, 1),
        ("table_c", 0.82, 2),
        ("table_d", 0.70, 3),
    ]

    rrf = ReciprocalRankFusion(k=60)
    fused = rrf.fuse(sparse_res, dense_res, top_k=4)

    # table_b is ranked #2 in sparse and #1 in dense -> should have highest combined RRF
    assert fused[0].table_name == "table_b"
    assert fused[0].sparse_rank == 2
    assert fused[0].dense_rank == 1

    expected_score_b = (1.0 / (60 + 2)) + (1.0 / (60 + 1))
    assert abs(fused[0].rrf_score - expected_score_b) < 1e-6
