"""Reciprocal Rank Fusion (RRF) with Dynamic Knee-Finding Cutoff."""

import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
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
    
    Includes dynamic 'knee-finding' cutoff based on the first derivative of the score distribution
    to avoid arbitrarily hardcoding a static top-k threshold.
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

    def find_knee_cutoff(
        self,
        candidates: List[FusedCandidate],
        min_k: int = 3,
        max_k: int = 50,
        steepness_factor: float = 1.5,
    ) -> Tuple[int, Dict[str, Any]]:
        """Calculates the dynamic 'knee' (elbow point) of the score distribution.
        
        Uses the first derivative (rate of decline) and perpendicular distance to chord
        to truncate the candidate pool where scores mathematically plummet.
        """
        n = len(candidates)
        if n <= min_k:
            return n, {"method": "trivial_small_n", "knee_index": n}

        upper_bound = min(n, max_k)
        scores = np.array([c.rrf_score for c in candidates[:upper_bound]], dtype=np.float64)

        # 1. Discrete first derivative (score drops between consecutive ranks)
        derivatives = scores[:-1] - scores[1:]

        # 2. Maximum drop (cliff detection)
        mean_drop = float(np.mean(derivatives))
        std_drop = float(np.std(derivatives))
        drop_threshold = mean_drop + steepness_factor * std_drop

        cliff_idx = None
        for i in range(min_k - 1, len(derivatives)):
            if derivatives[i] >= drop_threshold and derivatives[i] > 1e-5:
                cliff_idx = i + 1  # Truncate after the precipitous drop
                break

        # 3. Kneedle perpendicular distance to secant line between (0, scores[0]) and (M-1, scores[M-1])
        M = len(scores)
        if M > 2:
            x1, y1 = 0.0, float(scores[0])
            x2, y2 = float(M - 1), float(scores[-1])
            dx = x2 - x1
            dy = y2 - y1
            denom = math.sqrt(dx * dx + dy * dy) + 1e-9

            distances = []
            for i in range(M):
                xi, yi = float(i), float(scores[i])
                # 2D perpendicular distance from (xi, yi) to line through (x1, y1) and (x2, y2)
                # |(y2 - y1)*xi - (x2 - x1)*yi + x2*y1 - x1*y2| / denom
                dist = abs(dy * xi - dx * yi + x2 * y1 - x1 * y2) / denom
                distances.append(dist)

            valid_range_start = min_k - 1
            kneedle_idx = int(np.argmax(distances[valid_range_start:]) + valid_range_start + 1)
        else:
            kneedle_idx = min_k

        # Reconcile cliff detection with kneedle distance
        if cliff_idx is not None and cliff_idx <= kneedle_idx:
            chosen_cutoff = cliff_idx
            decision_rule = "first_derivative_cliff"
        else:
            chosen_cutoff = kneedle_idx
            decision_rule = "kneedle_max_distance"

        # Apply bounds [min_k, upper_bound]
        chosen_cutoff = max(min_k, min(chosen_cutoff, upper_bound))

        metadata = {
            "method": decision_rule,
            "knee_index": chosen_cutoff,
            "score_at_cutoff": float(candidates[chosen_cutoff - 1].rrf_score),
            "next_score": float(candidates[chosen_cutoff].rrf_score) if chosen_cutoff < n else None,
            "evaluated_candidates": upper_bound,
            "total_candidates": n,
        }
        return chosen_cutoff, metadata

    def fuse(
        self,
        sparse_results: List[Tuple[str, float, int]],  # (table_name, score, rank)
        dense_results: List[Tuple[str, float, int]],   # (table_name, score, rank)
        top_k: Optional[int] = None,
        dynamic_knee: bool = False,
        min_k: int = 3,
        max_k: int = 50,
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

        # Dynamic Knee-Finding cutoff
        if dynamic_knee and top_k is None:
            cutoff, _ = self.find_knee_cutoff(candidates, min_k=min_k, max_k=max_k)
            return candidates[:cutoff]

        if top_k is not None:
            return candidates[:top_k]
        return candidates
