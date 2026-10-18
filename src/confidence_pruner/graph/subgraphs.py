"""Decomposes candidate schema tables into competing join path subgraphs."""

from typing import Dict, List, Set, Tuple
import networkx as nx

from confidence_pruner.schema.models import DatabaseSchema
from confidence_pruner.types import SubgraphCluster


class SubgraphClusterExtractor:
    """Extracts and clusters candidate join subgraphs to detect competing paths.
    
    A candidate join subgraph represents a coherent hypothesis (join tree) for satisfying
    the query. Competing hypotheses arise when:
    1. A central router hub (e.g. users) branches into multiple distinct business domains
       (e.g., users + payments vs users + subscriptions vs users + orders).
    2. Candidate tables reside in disjoint connected components.
    3. Distinct join trees have competing aggregate relevance scores.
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
        min_hub_score: float = 0.50,
        complementary_threshold: float = 0.75,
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

            branch_hypotheses = self._extract_branch_hypotheses(
                comp_subg, table_scores, min_hub_score, complementary_threshold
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
        min_hub_score: float,
        complementary_threshold: float,
    ) -> List[Tuple[List[str], List[Tuple[str, str]]]]:
        """Identifies distinct business domain branch hypotheses stemming from a central router hub.
        
        Distinguishes complementary co-joined tables from competing domain paths:
        - Within a domain (e.g. plans + user_subscriptions + invoices), if multiple branches
          both score above complementary_threshold (>= 0.75), they are co-joined into a single tree.
        - Distinct competing domains (e.g. payments vs subscriptions) form alternative hypotheses.
        """
        if subgraph.number_of_nodes() <= 2:
            return [(list(subgraph.nodes()), list(subgraph.edges()))]

        hubs = [n for n, deg in subgraph.degree() if deg >= 2]
        if not hubs:
            return [(list(subgraph.nodes()), list(subgraph.edges()))]

        # Prioritize root router hubs (e.g., 'users' connecting multiple business domains)
        root_entities = {"users", "accounts", "clients", "customers"}
        router_hubs = [
            h for h in subgraph.nodes()
            if h.lower() in root_entities and subgraph.degree(h) >= 2 and table_scores.get(h, 0.0) >= min_hub_score
        ]
        
        if router_hubs:
            hub = router_hubs[0]
        else:
            branching_hubs = [
                n for n, deg in subgraph.degree()
                if deg >= 3 and table_scores.get(n, 0.0) >= min_hub_score
            ]
            if not branching_hubs:
                return [(list(subgraph.nodes()), list(subgraph.edges()))]
            hub = max(branching_hubs, key=lambda h: (subgraph.degree(h), table_scores.get(h, 0.0)))
        
        neighbors = list(subgraph.neighbors(hub))
        if len(neighbors) < 2:
            return [(list(subgraph.nodes()), list(subgraph.edges()))]

        g_no_hub = subgraph.copy()
        g_no_hub.remove_node(hub)
        branch_components = list(nx.connected_components(g_no_hub))

        if len(branch_components) <= 1:
            return [(list(subgraph.nodes()), list(subgraph.edges()))]

        # Evaluate branch average scores
        branch_scores = []
        for b in branch_components:
            avg_s = sum(table_scores.get(n, 0.0) for n in b) / len(b)
            branch_scores.append((avg_s, b))

        is_root_router = hub.lower() in root_entities
        high_branches = [b for avg_s, b in branch_scores if avg_s >= complementary_threshold]
        low_branches = [b for avg_s, b in branch_scores if avg_s < complementary_threshold]

        hypotheses: List[Tuple[List[str], List[Tuple[str, str]]]] = []

        if not is_root_router and len(high_branches) >= 2:
            # Complementary co-joined join tree
            co_nodes: Set[str] = set([hub])
            for b in high_branches:
                co_nodes.update(b)
            co_list = sorted(list(co_nodes))
            co_subg = subgraph.subgraph(co_list)
            hypotheses.append((co_list, list(co_subg.edges())))

            # Peripheral low branches form competing runner-ups without artificially borrowing S1's core hub
            for b in low_branches:
                b_nodes = sorted(list(b))
                b_subg = subgraph.subgraph(b_nodes)
                hypotheses.append((b_nodes, list(b_subg.edges())))
        else:
            # Each branch represents an alternative domain hypothesis
            for b in branch_components:
                branch_nodes = sorted(list(branch_nodes if False else b) + [hub])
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
