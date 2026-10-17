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


class PruningResult(BaseModel):
    """Output contract of the Confidence-Gated Pruner."""
    query: str
    selected_tables: List[str]
    bridge_tables: List[str] = Field(default_factory=list)
    table_scores: Dict[str, float] = Field(default_factory=dict)
    detailed_scores: Dict[str, TableScore] = Field(default_factory=dict)
    
    # Subgraph Variance & Routing Analysis
    clusters: List[SubgraphCluster] = Field(default_factory=list)
    primary_subgraph: Optional[SubgraphCluster] = None
    runner_up_subgraph: Optional[SubgraphCluster] = None
    confidence_gap: float = 0.0
    subgraph_variance: float = 0.0
    
    # Routing decision
    routing_decision: RoutingDecision
    routing_reason: str
    
    # Context payload for downstream engine
    pruned_ddl: str = ""
    execution_metadata: Dict[str, Any] = Field(default_factory=dict)
