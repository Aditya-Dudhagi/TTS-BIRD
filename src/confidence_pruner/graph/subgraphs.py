"""Decomposes candidate schema tables into competing join path subgraphs."""

from typing import Dict, List, Set, Tuple
import networkx as nx

from confidence_pruner.schema.models import DatabaseSchema
from confidence_pruner.types import SubgraphCluster


class SubgraphClusterExtractor:
    """Extracts and clusters candidate join subgraphs to detect competing paths.
    
    A candidate join subgraph represents a coherent hypothesis (join tree) for satisfying
    the query. Competing hypotheses arise when:
    1. Multiple distinct branches extend from a core hub entity (e.g., users -> payments vs users -> subscriptions).
    2. Candidate tables reside in disjoint connected components.
    3. Multiple alternative paths connect the same terminal entities.
    """

    def __init__(self, schema: DatabaseSchema):
        self.schema = schema
        self.fk_graph = nx.Graph()
        for t in schema.tables.keys():
            self.fk_graph.add_node(t)
        for fk in schema.foreign_keys:
            if self.fk_graph.has_node(fk.from_table) and self.fk_graph.has_node(fk.to_table):
                self.fk_graph.add_edge(fk.from_table, fk.to_table)

    def extract_clusters(
        self,
        candidate_tables: List[str],
        table_scores: Dict[str, float],
        min_table_score: float = 0.05,
        core_threshold: float = 0.50,
    ) -> List[SubgraphCluster]:
        """Extracts competing join path subgraphs from scored candidate tables."""
        active_tables = [
            t for t in candidate_tables
            if table_scores.get(t, 0.0) >= min_table_score and self.fk_graph.has_node(t)
        ]
        if not active_tables:
            return []

        induced = self.fk_graph.subgraph(active_tables).copy()
        raw_components = list(nx.connected_components(induced))
        
        clusters: List[SubgraphCluster] = []
        cluster_idx = 1

        for comp in raw_components:
            comp_nodes = list(comp)
            comp_subg = induced.subgraph(comp_nodes)

            # Check if this component has multiple distinct semantic branches from a hub entity
            branch_hypotheses = self._extract_branch_hypotheses(
                comp_subg, table_scores, core_threshold
            )

            if len(branch_hypotheses) > 1:
                for b_nodes, b_edges in branch_hypotheses:
                    cluster = self._build_cluster(
                        cluster_id=f"cluster_{cluster_idx}",
                        nodes=b_nodes,
                        edges=b_edges,
                        table_scores=table_scores,
                    )
                    clusters.append(cluster)
                    cluster_idx += 1
            else:
                cluster = self._build_cluster(
                    cluster_id=f"cluster_{cluster_idx}",
                    nodes=comp_nodes,
                    edges=list(comp_subg.edges()),
                    table_scores=table_scores,
                )
                clusters.append(cluster)
                cluster_idx += 1

        # Sort clusters by aggregate score descending
        clusters.sort(key=lambda c: c.aggregate_score, reverse=True)
        return clusters

    def _extract_branch_hypotheses(
        self,
        subgraph: nx.Graph,
        table_scores: Dict[str, float],
        core_threshold: float,
    ) -> List[Tuple[List[str], List[Tuple[str, str]]]]:
        """Identifies distinct branch hypotheses stemming from a central hub entity.
        
        Example: If 'users' (score 0.7) connects to:
          Branch A: {'user_subscriptions', 'plans', 'invoices'} (all relevant to subscriptions)
          Branch B: {'user_payments', 'payment_methods'} (relevant to payments)
        This separates Branch A and Branch B into competing join hypotheses.
        """
        if subgraph.number_of_nodes() <= 2:
            return [(list(subgraph.nodes()), list(subgraph.edges()))]

        # Candidate hubs are nodes with degree >= 2
        hubs = [n for n, deg in subgraph.degree() if deg >= 2]
        if not hubs:
            return [(list(subgraph.nodes()), list(subgraph.edges()))]

        # Prioritize the most central hub
        hub = max(hubs, key=lambda h: (subgraph.degree(h), table_scores.get(h, 0.0)))
        neighbors = list(subgraph.neighbors(hub))
        if len(neighbors) < 2:
            return [(list(subgraph.nodes()), list(subgraph.edges()))]

        # Disconnect the hub to discover peripheral branch components
        g_no_hub = subgraph.copy()
        g_no_hub.remove_node(hub)
        branch_components = list(nx.connected_components(g_no_hub))

        if len(branch_components) <= 1:
            # Fully interconnected / cycle; keep as single cohesive graph
            return [(list(subgraph.nodes()), list(subgraph.edges()))]

        # Check if the branches represent competing hypotheses or if multiple branches are mutually high-scoring
        # Each branch combined with the central hub forms a distinct candidate join path
        hypotheses: List[Tuple[List[str], List[Tuple[str, str]]]] = []
        for branch in branch_components:
            branch_nodes = sorted(list(branch) + [hub])
            branch_subg = subgraph.subgraph(branch_nodes)
            hypotheses.append((branch_nodes, list(branch_subg.edges())))

        return hypotheses

    def _build_cluster(
        self,
        cluster_id: str,
        nodes: List[str],
        edges: List[Tuple[str, str]],
        table_scores: Dict[str, float],
    ) -> SubgraphCluster:
        """Constructs a SubgraphCluster with aggregate scoring and join path summary."""
        scores = {n: table_scores.get(n, 0.0) for n in nodes}
        
        if nodes:
            # Weighted average: 60% mean score, 40% top table score
            mean_score = sum(scores.values()) / len(nodes)
            max_score = max(scores.values())
            aggregate = 0.6 * mean_score + 0.4 * max_score
        else:
            aggregate = 0.0

        if edges:
            summary = " <-> ".join([f"({u} - {v})" for u, v in edges])
        else:
            summary = ", ".join(nodes)

        return SubgraphCluster(
            cluster_id=cluster_id,
            tables=nodes,
            edges=edges,
            aggregate_score=round(aggregate, 4),
            join_path_summary=summary,
            table_scores=scores,
        )
