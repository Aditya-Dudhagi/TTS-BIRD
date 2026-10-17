"""Foreign Key Graph representation and Bridge Table Expansion."""

from typing import Dict, List, Optional, Set, Tuple
import networkx as nx
from networkx.algorithms.approximation.steinertree import steiner_tree
from pydantic import BaseModel, Field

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
    """Graph representation of database schema where nodes are tables and edges are Foreign Keys."""

    def __init__(self, schema: DatabaseSchema):
        self.schema = schema
        self.graph = nx.Graph()
        self._build_graph()

    def _build_graph(self) -> None:
        """Builds NetworkX graph from database schema foreign keys."""
        for table_name in self.schema.tables.keys():
            self.graph.add_node(table_name, metadata=self.schema.tables[table_name])

        for fk in self.schema.foreign_keys:
            if self.graph.has_node(fk.from_table) and self.graph.has_node(fk.to_table):
                self.graph.add_edge(
                    fk.from_table,
                    fk.to_table,
                    from_column=fk.from_column,
                    to_column=fk.to_column,
                    fk_relation=fk,
                )

    def find_shortest_join_path(self, table_a: str, table_b: str) -> Optional[List[str]]:
        """Returns the shortest path (list of table names) between two tables in the schema."""
        if not (self.graph.has_node(table_a) and self.graph.has_node(table_b)):
            return None
        try:
            return nx.shortest_path(self.graph, source=table_a, target=table_b)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return None

    def expand_candidates(
        self,
        candidate_tables: List[str],
        max_bridge_hops: int = 2,
    ) -> FKExpansionResult:
        """Inspects candidate tables and automatically injects bridge tables.
        
        If Table A and Table C were retrieved, but they can only be joined via Table B,
        Table B is injected into the candidate pool to prevent fractured schemas.
        """
        valid_candidates = [t for t in candidate_tables if self.graph.has_node(t)]
        candidate_set: Set[str] = set(valid_candidates)
        injected_bridges: Set[str] = set()
        bridge_reasons: Dict[str, str] = {}
        join_paths: List[List[str]] = []

        # 1. Pairwise shortest-path inspection for tightly coupled bridge nodes
        n = len(valid_candidates)
        for i in range(n):
            for j in range(i + 1, n):
                t1, t2 = valid_candidates[i], valid_candidates[j]
                path = self.find_shortest_join_path(t1, t2)
                if path and len(path) > 2:
                    # Intermediate nodes count = len(path) - 2
                    bridge_count = len(path) - 2
                    if bridge_count <= max_bridge_hops:
                        join_paths.append(path)
                        intermediates = path[1:-1]
                        for bridge in intermediates:
                            if bridge not in candidate_set:
                                injected_bridges.add(bridge)
                                bridge_reasons[bridge] = (
                                    f"FK join bridge between '{t1}' and '{t2}' via path: {' -> '.join(path)}"
                                )

        # 2. Steiner Tree expansion per connected component to guarantee minimal join connectivity
        # Group candidates by connected component in the schema graph
        for component in nx.connected_components(self.graph):
            terminals = list(candidate_set.intersection(component))
            if len(terminals) >= 2:
                sub_g = self.graph.subgraph(component)
                try:
                    st_tree = steiner_tree(sub_g, terminals)
                    for node in st_tree.nodes():
                        if node not in candidate_set:
                            injected_bridges.add(node)
                            if node not in bridge_reasons:
                                bridge_reasons[node] = (
                                    f"Steiner tree minimal connectivity bridge for component: {terminals}"
                                )
                except Exception:
                    pass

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
