"""Reciprocal Rank Fusion (RRF) for combining sparse and dense retrieval lists."""

from typing import Dict, List, Optional, Tuple
from pydantic import BaseModel, Field


class FusedCandidate(BaseModel):
    """Rank-fused table candidate."""
    table_name: str
    rrf_score: float
    sparse_rank: Optional[int] = None
    sparse_score: Optional[float] = None
    dense_rank: Optional[int] = None
    dense_score: Optional[float] = None


class ReciprocalRankFusion:
    """Merges Sparse (BM25) and Dense (Bi-Encoder) rankings using Reciprocal Rank Fusion.
    
    Formula:
        RRF_score(d) = sum_{m in M} w_m / (k + rank_m(d))
    where k is the rank smoothing constant (standard default is 60).
    """

    def __init__(
        self,
        k: int = 60,
        weight_sparse: float = 1.0,
        weight_dense: float = 1.0,
    ):
        self.k = k
        self.weight_sparse = weight_sparse
        self.weight_dense = weight_dense

    def fuse(
        self,
        sparse_results: List[Tuple[str, float, int]],  # (table_name, score, rank)
        dense_results: List[Tuple[str, float, int]],   # (table_name, score, rank)
        top_k: Optional[int] = None,
    ) -> List[FusedCandidate]:
        """Fuses sparse and dense result rankings into a single ordered candidate list."""
        all_tables = set()
        sparse_map: Dict[str, Tuple[float, int]] = {}
        for name, score, rank in sparse_results:
            sparse_map[name] = (score, rank)
            all_tables.add(name)

        dense_map: Dict[str, Tuple[float, int]] = {}
        for name, score, rank in dense_results:
            dense_map[name] = (score, rank)
            all_tables.add(name)

        candidates: List[FusedCandidate] = []
        for table in all_tables:
            rrf_score = 0.0
            
            s_score, s_rank = None, None
            if table in sparse_map:
                s_score, s_rank = sparse_map[table]
                rrf_score += self.weight_sparse / (self.k + s_rank)

            d_score, d_rank = None, None
            if table in dense_map:
                d_score, d_rank = dense_map[table]
                rrf_score += self.weight_dense / (self.k + d_rank)

            candidates.append(
                FusedCandidate(
                    table_name=table,
                    rrf_score=rrf_score,
                    sparse_rank=s_rank,
                    sparse_score=s_score,
                    dense_rank=d_rank,
                    dense_score=d_score,
                )
            )

        # Sort descending by RRF score
        candidates.sort(key=lambda c: c.rrf_score, reverse=True)

        if top_k is not None:
            return candidates[:top_k]
        return candidates
