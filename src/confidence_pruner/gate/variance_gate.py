"""Subgraph Variance Gate for Confidence-Gated Routing.

Implements the exact Subgraph Margin Calculation (Delta = S_1 - S_2) isolating the
decision boundary between competing topological clusters without long-tail statistical distortion.
"""

from typing import List, Optional, Tuple
import numpy as np

from confidence_pruner.types import RoutingDecision, SubgraphCluster


class SubgraphVarianceGate:
    """Calculates the exact Subgraph Margin Delta = S1 - S2 between competing join clusters.
    
    Why Subgraph Margin instead of global table variance:
    1. Table-level variance fails on valid multi-table JOINs (creating false negatives).
    2. Statistical variance (sigma^2) across all tables is distorted by the long tail of low scores.
    3. The Subgraph Margin isolates the precise decision boundary between the primary hypothesis (S1)
       and runner-up hypothesis (S2).
    """

    def __init__(
        self,
        variance_threshold: float = 0.18,
        min_confidence_floor: float = 0.35,
    ):
        self.variance_threshold = variance_threshold
        self.min_confidence_floor = min_confidence_floor

    def evaluate(
        self,
        clusters: List[SubgraphCluster],
    ) -> Tuple[RoutingDecision, str, float, float, Optional[SubgraphCluster], Optional[SubgraphCluster]]:
        """Evaluates candidate subgraph clusters using the exact margin Delta = S1 - S2.
        
        Returns:
            Tuple of:
            - RoutingDecision (DECO_SEARCH or SPIDER_AGENT)
            - routing_reason (detailed mathematical justification)
            - margin (Delta = S1 - S2)
            - subgraph_variance (statistical variance across clusters for telemetry)
            - primary_subgraph (S1)
            - runner_up_subgraph (S2)
        """
        if not clusters:
            return (
                RoutingDecision.SPIDER_AGENT,
                "No candidate join subgraphs met relevance thresholds. Schema context missing.",
                0.0,
                0.0,
                None,
                None,
            )

        # Sort clusters by aggregate score descending
        sorted_clusters = sorted(clusters, key=lambda c: c.aggregate_score, reverse=True)
        primary = sorted_clusters[0]

        # Case 1: Exactly 1 cluster
        if len(sorted_clusters) == 1:
            if primary.aggregate_score < self.min_confidence_floor:
                reason = (
                    f"Only one candidate subgraph found ({primary.join_path_summary}), but its score "
                    f"({primary.aggregate_score:.3f}) is below minimum confidence floor ({self.min_confidence_floor})."
                )
                return (
                    RoutingDecision.SPIDER_AGENT,
                    reason,
                    0.0,
                    0.0,
                    primary,
                    None,
                )
            
            reason = (
                f"Single unambiguous join path discovered [{primary.join_path_summary}] "
                f"with high confidence ({primary.aggregate_score:.3f})."
            )
            return (
                RoutingDecision.DECO_SEARCH,
                reason,
                primary.aggregate_score,
                1.0,
                primary,
                None,
            )

        # Case 2: Multiple competing clusters
        runner_up = sorted_clusters[1]
        cluster_scores = [c.aggregate_score for c in sorted_clusters]
        
        # Exact Margin Calculation: Delta = S1 - S2
        margin = round(float(primary.aggregate_score - runner_up.aggregate_score), 4)
        subgraph_variance = round(float(np.var(cluster_scores)), 4)

        # Check floor
        if primary.aggregate_score < self.min_confidence_floor:
            reason = (
                f"Primary candidate join path score ({primary.aggregate_score:.3f}) is below "
                f"minimum confidence floor ({self.min_confidence_floor}). Halting for interactive clarification."
            )
            return (
                RoutingDecision.SPIDER_AGENT,
                reason,
                margin,
                subgraph_variance,
                primary,
                runner_up,
            )

        # Check decision boundary margin: Delta >= tau
        if margin >= self.variance_threshold:
            reason = (
                f"High Subgraph Variance / Margin detected (Delta={margin:.3f} >= tau={self.variance_threshold}). "
                f"Decision boundary is clear: Top-1 Subgraph S1 [{primary.join_path_summary}] (score: {primary.aggregate_score:.3f}) "
                f"decisively outperforms Runner-Up S2 [{runner_up.join_path_summary}] (score: {runner_up.aggregate_score:.3f}). "
                f"Routing pruned schema directly to DecoSearch."
            )
            return (
                RoutingDecision.DECO_SEARCH,
                reason,
                margin,
                subgraph_variance,
                primary,
                runner_up,
            )
        else:
            reason = (
                f"Low Subgraph Variance / Ambiguity detected (Delta={margin:.3f} < tau={self.variance_threshold}). "
                f"Decision boundary is contested between competing join paths: "
                f"Top-1 S1 [{primary.join_path_summary}] (score: {primary.aggregate_score:.3f}) vs "
                f"Runner-Up S2 [{runner_up.join_path_summary}] (score: {runner_up.aggregate_score:.3f}). "
                f"Freezing SQL generation to prevent silent data corruption; routing to Spider-Agent for context recovery."
            )
            return (
                RoutingDecision.SPIDER_AGENT,
                reason,
                margin,
                subgraph_variance,
                primary,
                runner_up,
            )
