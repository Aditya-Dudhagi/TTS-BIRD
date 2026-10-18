"""Tests for KMB 2-approximation Steiner Tree algorithm with uniform edge weights."""

import networkx as nx
from confidence_pruner.graph.kmb_steiner import kmb_steiner_tree


def test_kmb_steiner_tree_chain():
    # Graph: A - B - C - D - E with uniform weights w=1
    g = nx.Graph()
    edges = [("A", "B"), ("B", "C"), ("C", "D"), ("D", "E")]
    for u, v in edges:
        g.add_edge(u, v, weight=1.0)

    # Terminals are A and E; bridge nodes B, C, D must be retained in the Steiner tree
    tree = kmb_steiner_tree(g, ["A", "E"])
    assert set(tree.nodes()) == {"A", "B", "C", "D", "E"}
    assert tree.number_of_edges() == 4


def test_kmb_steiner_tree_pruning_extra_leaves():
    # Graph:
    # A - B - C
    #     |
    #     X (non-terminal leaf)
    g = nx.Graph()
    g.add_edge("A", "B", weight=1.0)
    g.add_edge("B", "C", weight=1.0)
    g.add_edge("B", "X", weight=1.0)

    # Terminals: A and C
    tree = kmb_steiner_tree(g, ["A", "C"])
    # Non-terminal leaf X must be pruned!
    assert "X" not in tree.nodes()
    assert set(tree.nodes()) == {"A", "B", "C"}


def test_kmb_steiner_tree_star_topology():
    # Hub H connects to T1, T2, T3
    g = nx.Graph()
    g.add_edge("H", "T1", weight=1.0)
    g.add_edge("H", "T2", weight=1.0)
    g.add_edge("H", "T3", weight=1.0)
    g.add_edge("H", "Unrelated", weight=1.0)

    tree = kmb_steiner_tree(g, ["T1", "T2", "T3"])
    assert set(tree.nodes()) == {"H", "T1", "T2", "T3"}
    assert "Unrelated" not in tree.nodes()
