"""Confidence-Gated Schema Pruner Orchestrator.

Implements the thesis-grade 4-step pipeline with micro-retrieval upgrades:
1. Macro-Retrieval: Parallel Hybrid Search (BM25 + Dense + RRF + Dynamic Knee-Finding Cutoff)
2. Graph Topology: Foreign Key Expansion (KMB 2-Approximation Steiner Tree with uniform w=1)
2.5 Micro-Retrieval: Intra-Table Column Pruning with Structural Key Immunity (PK/FK) & Dynamic Threshold (>0.30)
3. Precision Scoring: Cross-Encoder Re-ranking on Miniaturized Serialization Templates (under 512 tokens)
4. Decision Math: Subgraph Margin Calculation (Delta = S1 - S2) & Confidence-Gated Routing Gate
"""

import time
from typing import Any, Dict, List, Optional

from confidence_pruner.gate.variance_gate import SubgraphVarianceGate
from confidence_pruner.graph.fk_graph import SchemaFKGraph
from confidence_pruner.graph.subgraphs import SubgraphClusterExtractor
from confidence_pruner.pruning.column_pruner import ColumnPruner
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
    ColumnPruningResult,
    PruningResult,
    RoutingDecision,
    TableScore,
)


class ConfidenceGatedPruner:
    """Enterprise schema pruner and deterministic routing gate."""

    def __init__(
        self,
        schema: DatabaseSchema,
        top_k_candidates: Optional[int] = None,
        use_dynamic_knee: bool = True,
        min_candidates: int = 3,
        max_candidates: int = 50,
        max_bridge_hops: int = 2,
        column_similarity_threshold: float = 0.30,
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
        self.use_dynamic_knee = use_dynamic_knee
        self.min_candidates = min_candidates
        self.max_candidates = max_candidates
        self.max_bridge_hops = max_bridge_hops
        self.bridge_score_retention = bridge_score_retention
        self.column_similarity_threshold = column_similarity_threshold

        # 1. Macro-Retrieval components
        self.bm25_retriever = BM25SchemaRetriever(schema)
        self.dense_retriever: BaseDenseRetriever = create_dense_retriever(
            schema, backend=dense_backend, model_name=dense_model_name
        )
        self.rrf = ReciprocalRankFusion(k=rrf_k)

        # 2. Graph & FK components (KMB Steiner Tree w=1)
        self.fk_graph = SchemaFKGraph(schema)
        self.cluster_extractor = SubgraphClusterExtractor(schema)

        # 2.5 Micro-Retrieval (Column Pruner)
        self.column_pruner = ColumnPruner(
            schema=schema,
            similarity_threshold=column_similarity_threshold,
            dense_retriever=self.dense_retriever,
        )

        # 3. Cross-Encoder component
        self.cross_encoder: BaseCrossEncoderReranker = create_cross_encoder_reranker(
            backend=cross_encoder_backend, model_name=cross_encoder_model_name
        )

        # 4. Variance Gate component (Exact Subgraph Margin Delta = S1 - S2)
        self.variance_gate = SubgraphVarianceGate(
            variance_threshold=variance_threshold,
            min_confidence_floor=min_confidence_floor,
        )

    def prune(self, query: str, evidence: Optional[str] = None) -> PruningResult:
        """Executes the full confidence-gated pruning pipeline for a user query."""
        start_time = time.time()
        metadata: Dict[str, Any] = {}

        # Concatenate domain evidence to form search query for retrieval and column pruning
        search_query = f"{query} {evidence}".strip() if evidence else query

        # -------------------------------------------------------------
        # Step 1: Parallel Hybrid Search with Dynamic Knee-Finding
        # -------------------------------------------------------------
        t0 = time.time()
        sparse_res = self.bm25_retriever.retrieve(search_query, top_k=self.max_candidates)
        dense_res = self.dense_retriever.retrieve(search_query, top_k=self.max_candidates)
        
        # Fuse using dynamic knee-finding cutoff (calculating first derivative of score curve)
        if self.use_dynamic_knee and self.top_k_candidates is None:
            fused = self.rrf.fuse(
                sparse_res,
                dense_res,
                dynamic_knee=True,
                min_k=self.min_candidates,
                max_k=self.max_candidates,
            )
            cutoff_k, knee_meta = self.rrf.find_knee_cutoff(
                fused, min_k=self.min_candidates, max_k=self.max_candidates
            )
            metadata["step1_knee_cutoff_metadata"] = knee_meta
        else:
            fused = self.rrf.fuse(
                sparse_res, dense_res, top_k=self.top_k_candidates or self.min_candidates
            )
            metadata["step1_knee_cutoff_metadata"] = {"method": "static_k", "top_k": len(fused)}

        fused_table_names = [c.table_name for c in fused]
        metadata["step1_hybrid_search_ms"] = round((time.time() - t0) * 1000, 2)
        metadata["step1_fused_candidates"] = fused_table_names

        # -------------------------------------------------------------
        # Step 2: Foreign Key Expansion via KMB Steiner Tree (w=1)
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
        # Step 2.5: Micro-Retrieval (Intra-Table Column Pruning)
        # -------------------------------------------------------------
        t2_5 = time.time()
        col_pruning_map: Dict[str, ColumnPruningResult] = self.column_pruner.prune_all(
            search_query, expanded_table_names
        )
        miniaturized_reps: Dict[str, str] = {
            name: res.miniaturized_text for name, res in col_pruning_map.items()
        }
        metadata["step2_5_column_pruning_ms"] = round((time.time() - t2_5) * 1000, 2)
        metadata["step2_5_columns_pruned_counts"] = {
            name: len(res.pruned_columns) for name, res in col_pruning_map.items()
        }

        # -------------------------------------------------------------
        # Step 3: Cross-Encoder Re-ranking on Miniaturized Templates
        # -------------------------------------------------------------
        t3 = time.time()
        raw_rerank_scores = self.cross_encoder.rerank_tables(
            search_query, expanded_table_names, self.schema, miniaturized_reps=miniaturized_reps
        )

        final_scores: Dict[str, float] = {}
        detailed_scores: Dict[str, TableScore] = {}
        fused_map = {c.table_name: c for c in fused}

        for t_name in expanded_table_names:
            ce_score = raw_rerank_scores.get(t_name, 0.0)
            is_bridge = t_name in expansion.injected_bridge_tables

            if is_bridge:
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

        metadata["step3_cross_encoder_ms"] = round((time.time() - t3) * 1000, 2)

        # -------------------------------------------------------------
        # Step 4: Subgraph Margin Calculation (Delta = S1 - S2) & Routing
        # -------------------------------------------------------------
        t4 = time.time()
        clusters = self.cluster_extractor.extract_clusters(
            expanded_table_names, final_scores
        )
        
        (
            decision,
            reason,
            margin,
            subgraph_variance,
            primary_subg,
            runner_up_subg,
        ) = self.variance_gate.evaluate(clusters)

        metadata["step4_variance_gate_ms"] = round((time.time() - t4) * 1000, 2)
        metadata["total_pipeline_ms"] = round((time.time() - start_time) * 1000, 2)

        # Determine which tables to pass forward
        if decision == RoutingDecision.DECO_SEARCH and primary_subg:
            selected_set = set(primary_subg.tables)
            for t_name, sc in final_scores.items():
                if sc >= 0.70:
                    selected_set.add(t_name)
            selected_tables = sorted(list(selected_set))
        else:
            selected_tables = sorted(list(expanded_table_names))

        pruned_schema = self.schema.filter_schema(selected_tables)
        pruned_ddl = pruned_schema.to_ddl()

        return PruningResult(
            query=query,
            selected_tables=selected_tables,
            bridge_tables=expansion.injected_bridge_tables,
            table_scores=final_scores,
            detailed_scores=detailed_scores,
            column_pruning=col_pruning_map,
            miniaturized_representations=miniaturized_reps,
            clusters=clusters,
            primary_subgraph=primary_subg,
            runner_up_subgraph=runner_up_subg,
            margin=margin,
            confidence_gap=margin,
            subgraph_variance=subgraph_variance,
            routing_decision=decision,
            routing_reason=reason,
            pruned_ddl=pruned_ddl,
            execution_metadata=metadata,
        )
