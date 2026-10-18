"""Kou-Markowsky-Berman (KMB) 2-Approximation Steiner Tree Algorithm.

Guarantees polynomial-time O(V log V) execution for connecting candidate tables
over database Foreign Key graphs using uniform edge weights (w=1).
"""

from typing import Dict, List, Optional, Set, Tuple
import networkx as nx


def kmb_steiner_tree(
    graph: nx.Graph,
    terminals: List[str],
    weight: str = "weight",
) -> nx.Graph:
    """Computes a 2-approximation of the Steiner Minimal Tree using the KMB algorithm.
    
    Given graph G = (V, E) with uniform edge weights w=1 and terminal set R:
    1. Metric Closure: Construct complete graph G_1 on R with edge weights = dist_G(u, v).
    2. Metric MST: Compute Minimum Spanning Tree T_1 of G_1.
    3. Path Union: Replace each edge in T_1 with the actual shortest path in G to form G_2.
    4. Subgraph MST: Compute Minimum Spanning Tree T_2 of G_2.
    5. Leaf Pruning: Iteratively prune non-terminal leaves from T_2 until all leaves are terminals.
    
    Returns:
        Steiner tree subgraph connecting the terminals with minimal foreign key joins.
    """
    valid_terminals = [t for t in terminals if graph.has_node(t)]
    if not valid_terminals:
        return nx.Graph()
    if len(valid_terminals) == 1:
        single = nx.Graph()
        single.add_node(valid_terminals[0])
        return single

    terminal_set = set(valid_terminals)
    result_tree = nx.Graph()

    # Partition terminals by connected components of graph
    for comp in nx.connected_components(graph):
        comp_terminals = [t for t in valid_terminals if t in comp]
        if len(comp_terminals) <= 1:
            if len(comp_terminals) == 1:
                result_tree.add_node(comp_terminals[0])
            continue

        comp_graph = graph.subgraph(comp)

        # Step 1: Metric Closure on comp_terminals
        metric_closure = nx.Graph()
        path_cache: Dict[Tuple[str, str], List[str]] = {}
        
        n_term = len(comp_terminals)
        for i in range(n_term):
            u = comp_terminals[i]
            # Single-source shortest paths from u to all other nodes in component
            lengths, paths = nx.single_source_dijkstra(comp_graph, source=u, weight=weight)
            for j in range(i + 1, n_term):
                v = comp_terminals[j]
                if v in lengths:
                    dist = lengths[v]
                    metric_closure.add_edge(u, v, weight=dist)
                    path_cache[(u, v)] = paths[v]
                    path_cache[(v, u)] = list(reversed(paths[v]))

        if metric_closure.number_of_edges() == 0:
            for t in comp_terminals:
                result_tree.add_node(t)
            continue

        # Step 2: Minimum Spanning Tree T_1 of Metric Closure
        t1 = nx.minimum_spanning_tree(metric_closure, weight="weight")

        # Step 3: Replace edges of T_1 with shortest paths in G to form G_2
        g2 = nx.Graph()
        for u, v in t1.edges():
            path = path_cache.get((u, v)) or path_cache.get((v, u))
            if path:
                for k in range(len(path) - 1):
                    p_u, p_v = path[k], path[k + 1]
                    edge_data = comp_graph.get_edge_data(p_u, p_v, default={weight: 1.0})
                    g2.add_edge(p_u, p_v, **edge_data)

        # Step 4: Minimum Spanning Tree T_2 of G_2
        t2 = nx.minimum_spanning_tree(g2, weight=weight)

        # Step 5: Prune non-terminal leaves until all leaves belong to terminal_set
        pruned = True
        while pruned:
            pruned = False
            leaves = [n for n, deg in t2.degree() if deg == 1 and n not in terminal_set]
            if leaves:
                t2.remove_nodes_from(leaves)
                pruned = True

        result_tree = nx.compose(result_tree, t2)

    return result_tree
