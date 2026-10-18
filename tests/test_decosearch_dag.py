"""Unit tests for DAGGraph topology sorting and cycle handling."""

import pytest
from decosearch.types import DAGGraph, DAGNode


def test_dag_topological_sort_linear():
    # 2 -> 1 -> 0
    # Edges format: [parent_id, child_id] (parent depends on child)
    nodes = [
        DAGNode(id=0, question="Final projection"),
        DAGNode(id=1, question="Aggregate data for @[2]"),
        DAGNode(id=2, question="Filter base records"),
    ]
    edges = [(0, 1), (1, 2)]
    dag = DAGGraph(nodes=nodes, edges=edges)

    order = dag.topological_order()
    # 2 must precede 1, which must precede 0
    assert order.index(2) < order.index(1) < order.index(0)
    assert order[-1] == 0  # Root node is final


def test_dag_branching():
    # 0 depends on 1 and 2; 1 depends on 3; 2 depends on 4
    nodes = [
        DAGNode(id=0, question="Join and project final answer"),
        DAGNode(id=1, question="Sum amounts for @[3]"),
        DAGNode(id=2, question="Count entries for @[4]"),
        DAGNode(id=3, question="Filter 2024 records"),
        DAGNode(id=4, question="Filter active accounts"),
    ]
    edges = [(0, 1), (0, 2), (1, 3), (2, 4)]
    dag = DAGGraph(nodes=nodes, edges=edges)

    order = dag.topological_order()
    assert order.index(3) < order.index(1)
    assert order.index(4) < order.index(2)
    assert order.index(1) < order.index(0)
    assert order.index(2) < order.index(0)
    assert order[-1] == 0


def test_dag_cycle_fallback():
    # Cycle: 0 -> 1 -> 0
    nodes = [
        DAGNode(id=0, question="Root"),
        DAGNode(id=1, question="Child"),
    ]
    edges = [(0, 1), (1, 0)]
    dag = DAGGraph(nodes=nodes, edges=edges)

    order = dag.topological_order()
    assert order[-1] == 0
