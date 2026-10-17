"""Confidence-Gated Schema Pruner Orchestrator.

Implements the 4-step pipeline:
1. Parallel Hybrid Search (BM25 Sparse + Dense Bi-Encoder + RRF)
2. Foreign Key Expansion (Bridge Table Injection)
3. Cross-Encoder Re-ranking (Token-aware calibrated scoring)
4. Subgraph Variance Calculation (Confidence-Gated Routing Gate)
"""

import time
from typing import Any, Dict, List, Optional

from confidence_pruner.gate.variance_gate import SubgraphVarianceGate
from confidence_pruner.graph.fk_graph import SchemaFKGraph
from confidence_pruner.graph.subgraphs import SubgraphClusterExtractor
from confidence_pruner.reranker.cross_encoder import (
    BaseCrossEncoderReranker,
    create_cross_encoder_reranker,
)
from confidence_pruner.schema.models import DatabaseSchema
from confidence_pruner.search.bm25_retriever import BM25SchemaRetriever
from confidence_pruner.search.dense_retriever import (
    BaseDenseRetriever,
    create_dense_retriever,
)
from confidence_pruner.search.hybrid_fusion import ReciprocalRankFusion
from confidence_pruner.types import (
    PruningResult,
    RoutingDecision,
    TableScore,
)


class ConfidenceGatedPruner:
    """Enterprise schema pruner and deterministic routing gate."""

    def __init__(
        self,
        schema: DatabaseSchema,
        top_k_candidates: int = 8,
        max_bridge_hops: int = 2,
        rrf_k: int = 60,
        variance_threshold: float = 0.18,
        min_confidence_floor: float = 0.35,
        dense_backend: str = "auto",
        dense_model_name: Optional[str] = None,
        cross_encoder_backend: str = "auto",
        cross_encoder_model_name: Optional[str] = None,
        bridge_score_retention: float = 0.50,
    ):
        self.schema = schema
        self.top_k_candidates = top_k_candidates
        self.max_bridge_hops = max_bridge_hops
        self.bridge_score_retention = bridge_score_retention

        # 1. Hybrid Search components
        self.bm25_retriever = BM25SchemaRetriever(schema)
        self.dense_retriever: BaseDenseRetriever = create_dense_retriever(
            schema, backend=dense_backend, model_name=dense_model_name
        )
        self.rrf = ReciprocalRankFusion(k=rrf_k)

        # 2. Graph & FK components
        self.fk_graph = SchemaFKGraph(schema)
        self.cluster_extractor = SubgraphClusterExtractor(schema)

        # 3. Cross-Encoder component
        self.cross_encoder: BaseCrossEncoderReranker = create_cross_encoder_reranker(
            backend=cross_encoder_backend, model_name=cross_encoder_model_name
        )

        # 4. Variance Gate component
        self.variance_gate = SubgraphVarianceGate(
            variance_threshold=variance_threshold,
            min_confidence_floor=min_confidence_floor,
        )

    def prune(self, query: str) -> PruningResult:
        """Executes the full confidence-gated pruning pipeline for a user query."""
        start_time = time.time()
        metadata: Dict[str, Any] = {}

        # -------------------------------------------------------------
        # Step 1: Parallel Hybrid Search (The Wide Net)
        # -------------------------------------------------------------
        t0 = time.time()
        sparse_res = self.bm25_retriever.retrieve(query, top_k=self.top_k_candidates * 2)
        dense_res = self.dense_retriever.retrieve(query, top_k=self.top_k_candidates * 2)
        fused = self.rrf.fuse(sparse_res, dense_res, top_k=self.top_k_candidates)
        fused_table_names = [c.table_name for c in fused]
        metadata["step1_hybrid_search_ms"] = round((time.time() - t0) * 1000, 2)
        metadata["step1_fused_candidates"] = fused_table_names

        # -------------------------------------------------------------
        # Step 2: Foreign Key (FK) Expansion (The Failsafe)
        # -------------------------------------------------------------
        t1 = time.time()
        expansion = self.fk_graph.expand_candidates(
            fused_table_names, max_bridge_hops=self.max_bridge_hops
        )
        expanded_table_names = expansion.expanded_tables
        metadata["step2_fk_expansion_ms"] = round((time.time() - t1) * 1000, 2)
        metadata["step2_injected_bridges"] = expansion.injected_bridge_tables
        metadata["step2_bridge_reasons"] = expansion.bridge_reasons

        # -------------------------------------------------------------
        # Step 3: Cross-Encoder Re-ranking (The Precision Scorer)
        # -------------------------------------------------------------
        t2 = time.time()
        raw_rerank_scores = self.cross_encoder.rerank_tables(
            query, expanded_table_names, self.schema
        )

        # Calibrate scores for injected bridge tables:
        # A bridge table might not match the query keywords directly, but is structurally
        # mandatory to connect Table A and Table C. We ensure bridge tables retain sufficient
        # score based on their connected neighbors so the join path is not prematurely severed.
        final_scores: Dict[str, float] = {}
        detailed_scores: Dict[str, TableScore] = {}
        fused_map = {c.table_name: c for c in fused}

        for t_name in expanded_table_names:
            ce_score = raw_rerank_scores.get(t_name, 0.0)
            is_bridge = t_name in expansion.injected_bridge_tables

            if is_bridge:
                # Inherit a portion of the highest connected candidate neighbor's score
                neighbors = [n for n, _ in self.schema.get_fk_neighbors(t_name) if n in raw_rerank_scores]
                neighbor_max = max([raw_rerank_scores[n] for n in neighbors], default=0.5)
                calibrated = max(ce_score, round(neighbor_max * self.bridge_score_retention, 4))
            else:
                calibrated = ce_score

            final_scores[t_name] = calibrated

            f_info = fused_map.get(t_name)
            detailed_scores[t_name] = TableScore(
                table_name=t_name,
                final_score=calibrated,
                sparse_rank=f_info.sparse_rank if f_info else None,
                dense_rank=f_info.dense_rank if f_info else None,
                rrf_score=f_info.rrf_score if f_info else 0.0,
                cross_encoder_score=ce_score,
                is_fk_bridge=is_bridge,
                injected_reason=expansion.bridge_reasons.get(t_name),
            )

        metadata["step3_cross_encoder_ms"] = round((time.time() - t2) * 1000, 2)

        # -------------------------------------------------------------
        # Step 4: Subgraph Variance Calculation (The Routing Gate)
        # -------------------------------------------------------------
        t3 = time.time()
        clusters = self.cluster_extractor.extract_clusters(
            expanded_table_names, final_scores
        )
        
        (
            decision,
            reason,
            confidence_gap,
            subgraph_variance,
            primary_subg,
            runner_up_subg,
        ) = self.variance_gate.evaluate(clusters)

        metadata["step4_variance_gate_ms"] = round((time.time() - t3) * 1000, 2)
        metadata["total_pipeline_ms"] = round((time.time() - start_time) * 1000, 2)

        # Determine which tables to pass forward
        if decision == RoutingDecision.DECO_SEARCH and primary_subg:
            # Confident: Pass the primary subgraph's tables + any high scoring tables
            selected_set = set(primary_subg.tables)
            for t_name, sc in final_scores.items():
                if sc >= 0.70:
                    selected_set.add(t_name)
            selected_tables = sorted(list(selected_set))
        else:
            # Ambiguous / Spider-Agent: pass all candidate tables involved in competing paths
            selected_tables = sorted(list(expanded_table_names))

        # Generate pruned DDL
        pruned_schema = self.schema.filter_schema(selected_tables)
        pruned_ddl = pruned_schema.to_ddl()

        return PruningResult(
            query=query,
            selected_tables=selected_tables,
            bridge_tables=expansion.injected_bridge_tables,
            table_scores=final_scores,
            detailed_scores=detailed_scores,
            clusters=clusters,
            primary_subgraph=primary_subg,
            runner_up_subgraph=runner_up_subg,
            confidence_gap=confidence_gap,
            subgraph_variance=subgraph_variance,
            routing_decision=decision,
            routing_reason=reason,
            pruned_ddl=pruned_ddl,
            execution_metadata=metadata,
        )
