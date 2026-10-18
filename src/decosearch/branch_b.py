"""Branch B: DAG Decomposition with Structured CTE Reasoning."""

import json
import logging
from typing import Any, Dict, List, Optional
import networkx as nx

from decosearch.client import (
    GroqClientWrapper,
    MODEL_REASONING,
    extract_json_from_response,
    extract_sql_from_response,
)
from decosearch.executor import sanitize_sql
from decosearch.prompts.decomposer_prompt import build_decomposer_prompt
from decosearch.types import DAGGraph, DAGNode

logger = logging.getLogger(__name__)


class DAGDecomposer:
    """Decomposes complex queries into a Directed Acyclic Graph of CTE transformations."""

    def __init__(
        self,
        client: Optional[GroqClientWrapper] = None,
        model: str = MODEL_REASONING,
    ):
        self.client = client or GroqClientWrapper()
        self.model = model

    def decompose(
        self,
        question: str,
        schema_ddl: str,
        evidence: Optional[str] = None,
    ) -> DAGGraph:
        """Decomposes user question into a validated DAG of sub-questions."""
        prompt = build_decomposer_prompt(question=question, schema_ddl=schema_ddl, evidence=evidence)

        raw_response = self.client.complete(
            prompt=prompt,
            model=self.model,
            temperature=0.0,
            response_format_json=True,
        )

        data = extract_json_from_response(raw_response)
        nodes_raw = data.get("nodes", [])
        edges_raw = data.get("edges", [])

        # Validate and construct DAGNodes
        nodes: List[DAGNode] = []
        for n in nodes_raw:
            nid = int(n.get("id", len(nodes)))
            nq = str(n.get("question", "")).strip()
            nodes.append(DAGNode(id=nid, question=nq))

        edges: List[tuple[int, int]] = []
        for e in edges_raw:
            if isinstance(e, (list, tuple)) and len(e) >= 2:
                edges.append((int(e[0]), int(e[1])))

        # Ensure node 0 exists (root precision rule)
        node_ids = {n.id for n in nodes}
        if 0 not in node_ids:
            nodes.append(DAGNode(id=0, question=f"Final projection for: {question}"))

        # Verify acyclic property using NetworkX
        g = nx.DiGraph()
        for n in nodes:
            g.add_node(n.id)
        for parent, child in edges:
            g.add_edge(child, parent)

        if not nx.is_directed_acyclic_graph(g):
            logger.warning("Cycle detected in LLM-generated DAG! Breaking cycle.")
            # Break edges that introduce cycles
            acyclic_edges = []
            test_g = nx.DiGraph()
            for n in nodes:
                test_g.add_node(n.id)
            for p, c in edges:
                test_g.add_edge(c, p)
                if nx.is_directed_acyclic_graph(test_g):
                    acyclic_edges.append((p, c))
                else:
                    test_g.remove_edge(c, p)
            edges = acyclic_edges

        return DAGGraph(nodes=nodes, edges=edges)

    def generate_dag_sql(
        self,
        dag: DAGGraph,
        question: str,
        schema_ddl: str,
        evidence: Optional[str] = None,
    ) -> str:
        """Compiles DAG nodes into an atomic SQLite Common Table Expression (CTE) query."""
        evidence_text = evidence if evidence else "None"
        topo_order = dag.topological_order()

        dag_plan_lines = ["DAG Execution Plan (Leaf to Root):"]
        for nid in topo_order:
            node = dag.get_node(nid)
            q_text = node.question if node else "Transformation"
            role = "Root Node (Final Projection)" if nid == 0 else f"Intermediate Node {nid}"
            dag_plan_lines.append(f"- {role} (id={nid}): {q_text}")

        dag_plan_str = "\n".join(dag_plan_lines)

        prompt = f"""You are an expert SQLite engineer. You must convert the following structured DAG decomposition plan into a single, cohesive, executable SQLite query using Common Table Expressions (WITH ... AS ...).

Database Schema:
{schema_ddl}

User Question: {question}

CRITICAL DOMAIN EVIDENCE & BUSINESS LOGIC (ABSOLUTE GROUND TRUTH):
{evidence_text}

{dag_plan_str}

STRICT SQLITE CTE INSTRUCTIONS:
1. Materialize intermediate nodes as CTEs (e.g. `WITH cte_1 AS (SELECT ...), cte_2 AS (SELECT ...)`).
2. Root Node (id=0) must perform the final SELECT from the CTEs and/or base tables.
3. Case-Insensitive & Fuzzy Matching (Prevent Empty Sets): SQLite string comparisons are case-sensitive and benchmark tables contain dirty formatting. ALWAYS use LOWER() or LIKE with wildcards (e.g. `LOWER(col) = LOWER('val')` or `LOWER(col) LIKE LOWER('%val%')` / `col LIKE '%val%'`) for all string filters.
4. Explicit JOIN ... ON syntax matching foreign keys.
5. Deduplication: Use `DISTINCT` when selecting entity attributes, names, URLs, or years joined across tables to prevent duplicate rows.
6. Column Precision: Output only the exact column(s) requested by the user question.
7. Return a clean, runnable SQLite query in JSON format.
8. Keep chain_of_thought_reasoning brief (under 1-2 sentences) and provide the complete SQL.
9. Domain Evidence is ABSOLUTE GROUND TRUTH: If the hint states that X is a name of Y (e.g. 'Shanghai is a name of location'), match and filter on that exact column (e.g. `location`, NOT `country`). If the hint defines formulas or value mappings, use that exact logic. Do not deviate.

Output JSON:
{{
  "chain_of_thought_reasoning": "Brief 1-sentence explanation of CTE steps.",
  "SQL": "WITH cte_1 AS (...) SELECT ..."
}}"""

        raw_response = self.client.complete(
            prompt=prompt,
            model=self.model,
            temperature=0.0,
            response_format_json=True,
        )

        sql = extract_sql_from_response(raw_response)
        clean_sql = sanitize_sql(sql)
        dag.compiled_sql = clean_sql
        return clean_sql
