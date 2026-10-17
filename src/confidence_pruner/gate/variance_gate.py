"""Subgraph Variance Gate for Confidence-Gated Routing."""

from typing import List, Optional, Tuple
import numpy as np

from confidence_pruner.types import RoutingDecision, SubgraphCluster


class SubgraphVarianceGate:
    """Calculates uncertainty/variance between competing join subgraphs and routes accordingly.
    
    If variance between primary and runner-up join paths is high:
        -> Confident in a single join path -> Route to DecoSearch.
    If variance is low (competing join paths scored similarly):
        -> Ambiguity detected -> Freeze generation -> Route to Spider-Agent for clarification.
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
        """Evaluates candidate subgraph clusters.
        
        Returns:
            Tuple of:
            - RoutingDecision (DECO_SEARCH or SPIDER_AGENT)
            - routing_reason (detailed explanation)
            - confidence_gap (score difference between primary and runner-up)
            - subgraph_variance (statistical variance across candidate cluster scores)
            - primary_subgraph (top candidate cluster)
            - runner_up_subgraph (second candidate cluster, if any)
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
                f"Single unambiguous join path discovered ({primary.join_path_summary}) "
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
        
        confidence_gap = round(float(primary.aggregate_score - runner_up.aggregate_score), 4)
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
                confidence_gap,
                subgraph_variance,
                primary,
                runner_up,
            )

        # Check variance / confidence gap
        if confidence_gap >= self.variance_threshold:
            reason = (
                f"High Subgraph Variance detected (gap={confidence_gap:.3f} >= {self.variance_threshold}). "
                f"System is mathematically confident in primary join path: [{primary.join_path_summary}] "
                f"(score: {primary.aggregate_score:.3f} vs runner-up: {runner_up.aggregate_score:.3f})."
            )
            return (
                RoutingDecision.DECO_SEARCH,
                reason,
                confidence_gap,
                subgraph_variance,
                primary,
                runner_up,
            )
        else:
            reason = (
                f"Low Subgraph Variance / Ambiguity detected (gap={confidence_gap:.3f} < {self.variance_threshold}). "
                f"System is conflicted between competing join paths: "
                f"Path A [{primary.join_path_summary}] (score: {primary.aggregate_score:.3f}) vs "
                f"Path B [{runner_up.join_path_summary}] (score: {runner_up.aggregate_score:.3f}). "
                f"Freezing SQL generation to prevent hallucinations; routing to Spider-Agent for interactive disambiguation."
            )
            return (
                RoutingDecision.SPIDER_AGENT,
                reason,
                confidence_gap,
                subgraph_variance,
                primary,
                runner_up,
            )
