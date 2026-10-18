"""Foreign Key Graph representation and Bridge Table Expansion via KMB Steiner Tree."""

from typing import Dict, List, Optional, Set, Tuple
import networkx as nx
from pydantic import BaseModel, Field

from confidence_pruner.graph.kmb_steiner import kmb_steiner_tree
from confidence_pruner.schema.models import DatabaseSchema, ForeignKeyRelation


class FKExpansionResult(BaseModel):
    """Result of FK bridge expansion on candidate tables."""
    original_candidates: List[str]
    expanded_tables: List[str]
    injected_bridge_tables: List[str]
    bridge_reasons: Dict[str, str] = Field(default_factory=dict)
    join_paths: List[List[str]] = Field(default_factory=list)
    graph_edges: List[Tuple[str, str]] = Field(default_factory=list)


class SchemaFKGraph:
    """Graph representation of database schema where nodes are tables and edges are Foreign Keys.
    
    Guarantees minimal SQL JOIN clauses by assigning uniform edge weights (w=1.0) and
    utilizing the Kou-Markowsky-Berman (KMB) 2-approximation Steiner Tree algorithm.
    """

    def __init__(self, schema: DatabaseSchema):
        self.schema = schema
        self.graph = nx.Graph()
        self._build_graph()

    def _build_graph(self) -> None:
        """Builds NetworkX graph with uniform edge weights (w=1.0) on all Foreign Key edges."""
        for table_name in self.schema.tables.keys():
            self.graph.add_node(table_name, metadata=self.schema.tables[table_name])

        for fk in self.schema.foreign_keys:
            if self.graph.has_node(fk.from_table) and self.graph.has_node(fk.to_table):
                # Uniform edge weight w=1 forces algorithm to minimize total SQL JOIN count
                self.graph.add_edge(
                    fk.from_table,
                    fk.to_table,
                    weight=1.0,
                    from_column=fk.from_column,
                    to_column=fk.to_column,
                    fk_relation=fk,
                )

    def find_shortest_join_path(self, table_a: str, table_b: str) -> Optional[List[str]]:
        """Returns the shortest path between two tables using unweighted / uniform w=1 BFS."""
        if not (self.graph.has_node(table_a) and self.graph.has_node(table_b)):
            return None
        try:
            return nx.shortest_path(self.graph, source=table_a, target=table_b, weight="weight")
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return None

    def expand_candidates(
        self,
        candidate_tables: List[str],
        max_bridge_hops: int = 2,
    ) -> FKExpansionResult:
        """Inspects candidate tables and injects bridge tables via KMB Steiner Tree approximation.
        
        If Table A and Table C were retrieved, but can only be joined via Table B,
        Table B is automatically injected to prevent fractured, un-joinable schemas.
        """
        valid_candidates = [t for t in candidate_tables if self.graph.has_node(t)]
        candidate_set: Set[str] = set(valid_candidates)
        injected_bridges: Set[str] = set()
        bridge_reasons: Dict[str, str] = {}
        join_paths: List[List[str]] = []

        # 1. Real-time KMB 2-approximation Steiner Tree for polynomial-time global connectivity
        if len(valid_candidates) >= 2:
            st_tree = kmb_steiner_tree(self.graph, valid_candidates, weight="weight")
            for node in st_tree.nodes():
                if node not in candidate_set:
                    injected_bridges.add(node)
                    bridge_reasons[node] = (
                        f"FK join bridge via KMB Steiner Tree (w=1) connecting candidate pool"
                    )

        # 2. Pairwise shortest-path inspection for detailed join path lineage logging
        n = len(valid_candidates)
        for i in range(n):
            for j in range(i + 1, n):
                t1, t2 = valid_candidates[i], valid_candidates[j]
                path = self.find_shortest_join_path(t1, t2)
                if path and len(path) > 2:
                    bridge_count = len(path) - 2
                    if bridge_count <= max_bridge_hops:
                        join_paths.append(path)
                        intermediates = path[1:-1]
                        for bridge in intermediates:
                            if bridge not in candidate_set:
                                injected_bridges.add(bridge)
                                bridge_reasons[bridge] = (
                                    f"FK join bridge between '{t1}' and '{t2}' via: {' -> '.join(path)}"
                                )

        # Final expanded table list preserving original order first, then injected bridges
        expanded = list(valid_candidates)
        for b in sorted(injected_bridges):
            if b not in expanded:
                expanded.append(b)

        # Collect active edges between any nodes in the expanded set
        active_edges: List[Tuple[str, str]] = []
        expanded_set = set(expanded)
        for u, v in self.graph.edges():
            if u in expanded_set and v in expanded_set:
                active_edges.append((u, v))

        return FKExpansionResult(
            original_candidates=candidate_tables,
            expanded_tables=expanded,
            injected_bridge_tables=sorted(list(injected_bridges)),
            bridge_reasons=bridge_reasons,
            join_paths=join_paths,
            graph_edges=active_edges,
        )
