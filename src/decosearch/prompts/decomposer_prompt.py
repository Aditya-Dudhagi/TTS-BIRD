"""C.2 DAG Decomposition Planner prompt construction."""

from typing import Optional


def build_decomposer_prompt(
    question: str,
    schema_ddl: str,
    evidence: Optional[str] = None,
) -> str:
    """Builds the C.2 DAG Decomposition Planner prompt following paper specification."""
    evidence_block = f"\n\nCRITICAL DOMAIN EVIDENCE & BUSINESS LOGIC (GROUND TRUTH):\n{evidence}" if evidence else ""

    prompt = f"""You are a specialized SQL Architect and Query Planner. Your task is to decompose a complex natural language question into a logically sound dependency graph (DAG) of simpler sub-questions.

MISSION: Break the question into atomic, executable steps where each step produces a result required by the next.

STRICT DECOMPOSITION RULES:
• 1. MANDATORY IDENTIFIER PASSING: If Step A depends on Step B, Step B MUST return a specific identifier (like an ID, Code, or Name) that Step A can use for filtering. Example: "Find the IDs of..." followed by "Find the details for IDs in @[ID]".
• 2. PLACEHOLDER SYNTAX: Use @[node_id] to reference the result of a previous step.
• 3. EVIDENCE IS THE MAP (GROUND TRUTH): BIRD Evidence contains formulas, domain rules, and value mappings. If the evidence says "'Active' means status=1" or specifies a mathematical ratio, create an intermediate step that calculates that specific metric or filter.
• 4. NO FRAGMENTATION: Do not create a new node for every single clause. Only decompose if the result of one query is logically required to build the next (e.g., finding an intermediate aggregated metric/ID to filter or join).
• 5. ROOT NODE PRECISION: The root node (ID 0) must be the final transformation. It should return the exact column(s) requested in the original question using the results from its children.
• 6. EDGES CONVENTION: Edges are formatted as [parent_id, child_id], where parent_id depends on child_id. Flow proceeds from leaf nodes to root node 0.

Input:
Database Schema:
{schema_ddl}

Question: {question}{evidence_block}

Output Format (JSON Only):
• Output must be a single JSON object with "nodes" and "edges".
• Nodes: id (integer) and question (string).
• Edges: list of [parent_id, child_id] pairs where parent depends on child.
• Root node MUST have id: 0.

Example JSON output structure:
{{
  "nodes": [
    {{"id": 1, "question": "Filter the initial set of entities and return their ID"}},
    {{"id": 0, "question": "Join the details for the entities in @[1] and project the requested metrics"}}
  ],
  "edges": [
    [0, 1]
  ]
}}

Output only the valid JSON representation of the graph."""
    return prompt


def build_node_sql_prompt(
    node_id: int,
    node_question: str,
    schema_ddl: str,
    preceding_ctes_context: str,
    evidence: Optional[str] = None,
) -> str:
    """Builds a prompt to generate SQLite sub-SQL or CTE for a single DAG node."""
    evidence_text = evidence if evidence else "None"
    cte_block = (
        f"\nPreceding Intermediate CTEs / Subqueries:\n{preceding_ctes_context}\n"
        if preceding_ctes_context
        else ""
    )

    prompt = f"""You are an expert SQL generator solving Node {node_id} of a decomposed query DAG.

Input Schema:
{schema_ddl}
{cte_block}
Node {node_id} Task: {node_question}
Hint (Evidence): {evidence_text}

MANDATORY SQLite RULES:
1. Reference any preceding step results as CTE virtual tables if applicable (e.g. referencing cte_{node_id - 1}).
2. Use LOWER() or LIKE for string comparisons.
3. Explicit JOIN ... ON syntax.
4. Output valid SQLite SELECT syntax.

Output JSON format:
{{
  "sub_sql": "SELECT ... FROM ...",
  "explanation": "Brief reasoning"
}}"""
    return prompt
