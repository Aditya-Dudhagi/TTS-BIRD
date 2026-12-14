"""Type definitions and data structures for Component 2: DecoSearch."""

from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel, Field


class QueryComplexity(str, Enum):
    """Query complexity classified by the LLM Judger."""
    SIMPLE = "simple"
    COMPLEX = "complex"


class JudgerResult(BaseModel):
    """Output of LLM Judger routing step."""
    needs_decomposition: bool
    complexity: QueryComplexity
    reasoning: str
    model_used: str = "openai/gpt-oss-20b"


class ExecutionResult(BaseModel):
    """Result of executing SQL against SQLite database."""
    success: bool
    rows: List[Tuple[Any, ...]] = Field(default_factory=list)
    column_names: List[str] = Field(default_factory=list)
    row_count: int = 0
    error_message: Optional[str] = None
    execution_time_ms: float = 0.0
    executed_sql: Optional[str] = None


class DAGNode(BaseModel):
    """A single logical transformation node in the decomposition DAG."""
    id: int
    question: str
    sub_sql: Optional[str] = None
    output_identifiers: List[str] = Field(default_factory=list)
    executed: bool = False
    execution_error: Optional[str] = None


class DAGGraph(BaseModel):
    """Directed Acyclic Graph representing decomposed query steps."""
    nodes: List[DAGNode] = Field(default_factory=list)
    edges: List[Tuple[int, int]] = Field(default_factory=list)  # [parent_id, child_id]
    compiled_sql: Optional[str] = None

    def get_node(self, node_id: int) -> Optional[DAGNode]:
        for n in self.nodes:
            if n.id == node_id:
                return n
        return None

    def topological_order(self) -> List[int]:
        """Calculates bottom-up execution order from leaves to root (node 0)."""
        import networkx as nx
        g = nx.DiGraph()
        for n in self.nodes:
            g.add_node(n.id)
        # Edges are [parent, child], meaning parent depends on child (child -> parent flow)
        for parent, child in self.edges:
            g.add_edge(child, parent)
        try:
            return list(nx.topological_sort(g))
        except nx.NetworkXUnfeasible:
            # Fallback if cycle detected: sort by node ID descending to 0
            return sorted([n.id for n in self.nodes if n.id != 0], reverse=True) + [0]


class BranchUsed(str, Enum):
    """Execution branch that handled the query."""
    BRANCH_A_DIRECT = "Branch A (Single-Pass Direct)"
    BRANCH_B_DAG = "Branch B (DAG Decomposition)"


class DecoSearchResult(BaseModel):
    """Final output contract of DecoSearch pipeline."""
    query: str
    generated_sql: str
    branch_used: BranchUsed
    judger_result: JudgerResult
    
    # Branch A status
    branch_a_attempted: bool = False
    branch_a_error: Optional[str] = None
    
    # Branch B DAG status
    dag_graph: Optional[DAGGraph] = None
    
    # Refinement loop telemetry
    refinement_iterations: int = 0
    refinement_history: List[Dict[str, Any]] = Field(default_factory=list)
    
    # SQLite local execution validation
    execution_result: Optional[ExecutionResult] = None
    
    # Escalation to Spider-Agent if execution fails after max 2 refinement iterations
    escalate_to_spider_agent: bool = False
    escalation_reason: Optional[str] = None
    locked_subgraph_tables: List[str] = Field(default_factory=list)
    
    execution_metadata: Dict[str, Any] = Field(default_factory=dict)
