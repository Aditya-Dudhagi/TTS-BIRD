"""Tests for Dynamic Knee-Finding Cutoff in Hybrid Search RRF."""

from confidence_pruner.search.hybrid_fusion import FusedCandidate, ReciprocalRankFusion


def test_dynamic_knee_cutoff_steep_cliff():
    rrf = ReciprocalRankFusion()

    # Scores with an obvious drop after rank 4:
    # 0.032, 0.031, 0.030, 0.029, then steep drop to 0.005, 0.004, 0.003
    candidates = [
        FusedCandidate(table_name="t1", rrf_score=0.032),
        FusedCandidate(table_name="t2", rrf_score=0.031),
        FusedCandidate(table_name="t3", rrf_score=0.030),
        FusedCandidate(table_name="t4", rrf_score=0.029),
        FusedCandidate(table_name="t5", rrf_score=0.005),
        FusedCandidate(table_name="t6", rrf_score=0.004),
        FusedCandidate(table_name="t7", rrf_score=0.003),
        FusedCandidate(table_name="t8", rrf_score=0.002),
    ]

    cutoff_idx, metadata = rrf.find_knee_cutoff(candidates, min_k=3, max_k=20)

    # Knee must truncate right around index 4, avoiding the long tail of irrelevant tables
    assert cutoff_idx == 4
    assert metadata["score_at_cutoff"] == 0.029
    assert metadata["next_score"] == 0.005


def test_dynamic_knee_cutoff_respects_min_k():
    rrf = ReciprocalRankFusion()
    candidates = [
        FusedCandidate(table_name="t1", rrf_score=0.050),
        FusedCandidate(table_name="t2", rrf_score=0.010),
        FusedCandidate(table_name="t3", rrf_score=0.009),
    ]

    cutoff_idx, _ = rrf.find_knee_cutoff(candidates, min_k=3, max_k=10)
    assert cutoff_idx == 3


def test_fuse_with_dynamic_knee_flag():
    rrf = ReciprocalRankFusion()
    sparse_res = [(f"table_{i}", 10.0 - i, i + 1) for i in range(15)]
    dense_res = [(f"table_{i}", 1.0 - (i * 0.05), i + 1) for i in range(15)]

    # Dynamic knee should automatically truncate rather than returning all 15
    fused = rrf.fuse(sparse_res, dense_res, dynamic_knee=True, min_k=3, max_k=10)
    assert 3 <= len(fused) <= 10
