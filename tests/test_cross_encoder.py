"""Tests for Step 3: Cross-Encoder Re-ranking and Calibrated Scoring."""

from pathlib import Path
from confidence_pruner.reranker.cross_encoder import CalibratedLexicalCrossEncoder
from confidence_pruner.schema.loader import SchemaLoader


def test_cross_encoder_scoring_calibration():
    schema_path = Path(__file__).parent.parent / "examples" / "enterprise_schema.json"
    schema = SchemaLoader.from_json_file(schema_path)
    reranker = CalibratedLexicalCrossEncoder()

    query = "List all customer emails and created dates"
    tables = ["users", "products", "categories"]

    scores = reranker.rerank_tables(query, tables, schema)

    # All scores must be strictly bounded in [0.0, 1.0]
    for t, s in scores.items():
        assert 0.0 <= s <= 1.0

    # 'users' table directly contains 'email' and 'created_at' -> must score substantially higher than products
    assert scores["users"] > scores["products"]
    assert scores["users"] > scores["categories"]
    assert scores["users"] > 0.60
