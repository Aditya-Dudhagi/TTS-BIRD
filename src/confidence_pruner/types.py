"""Type definitions and data structures for the Confidence-Gated Pruner."""

from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class RoutingDecision(str, Enum):
    """Routing targets for the confidence-gated pipeline."""
    DECO_SEARCH = "DecoSearch"
    SPIDER_AGENT = "Spider-Agent"


class TableScore(BaseModel):
    """Detailed score breakdown for a candidate table."""
    table_name: str
    final_score: float = Field(..., ge=0.0, le=1.0)
    sparse_rank: Optional[int] = None
    dense_rank: Optional[int] = None
    rrf_score: float = 0.0
    cross_encoder_score: float = 0.0
    is_fk_bridge: bool = False
    injected_reason: Optional[str] = None


class SubgraphCluster(BaseModel):
    """A connected subgraph representing a candidate join path."""
    cluster_id: str
    tables: List[str]
    edges: List[tuple[str, str]] = Field(default_factory=list)
    aggregate_score: float = 0.0
    join_path_summary: str = ""
    table_scores: Dict[str, float] = Field(default_factory=dict)


class ColumnPruningResult(BaseModel):
    """Micro-retrieval result: column-level pruning for a single table."""
    table_name: str
    primary_keys: List[str] = Field(default_factory=list)
    foreign_keys: List[str] = Field(default_factory=list)
    relevant_columns: List[str] = Field(default_factory=list)
    pruned_columns: List[str] = Field(default_factory=list)
    miniaturized_text: str = ""
    column_similarities: Dict[str, float] = Field(default_factory=dict)


class PruningResult(BaseModel):
    """Output contract of the Confidence-Gated Pruner."""
    query: str
    selected_tables: List[str]
    bridge_tables: List[str] = Field(default_factory=list)
    table_scores: Dict[str, float] = Field(default_factory=dict)
    detailed_scores: Dict[str, TableScore] = Field(default_factory=dict)
    
    # Step 2.5: Micro-Retrieval (Column Pruning)
    column_pruning: Dict[str, ColumnPruningResult] = Field(default_factory=dict)
    miniaturized_representations: Dict[str, str] = Field(default_factory=dict)
    
    # Step 4: Subgraph Decision Math & Routing Analysis
    clusters: List[SubgraphCluster] = Field(default_factory=list)
    primary_subgraph: Optional[SubgraphCluster] = None
    runner_up_subgraph: Optional[SubgraphCluster] = None
    margin: float = 0.0  # Exact decision boundary: Delta = S1 - S2
    confidence_gap: float = 0.0  # Alias for backward compatibility
    subgraph_variance: float = 0.0
    
    # Routing decision
    routing_decision: RoutingDecision
    routing_reason: str
    
    # Context payload for downstream engine
    pruned_ddl: str = ""
    execution_metadata: Dict[str, Any] = Field(default_factory=dict)
