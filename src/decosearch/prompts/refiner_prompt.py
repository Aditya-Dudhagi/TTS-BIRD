"""C.4 SQL Refiner and C.5 Topology Refiner prompt constructors."""

import json
from typing import Any, Dict, List, Optional


def build_sql_refiner_prompt(
    question: str,
    schema_ddl: str,
    evidence: Optional[str],
    failing_sql: str,
    error_message: str,
    history: Optional[List[Dict[str, str]]] = None,
) -> str:
    """Builds C.4 SQL Refiner prompt to repair a failed SQL query using execution traceback."""
    evidence_text = evidence if evidence else "None"
    
    history_lines = []
    if history:
        for idx, item in enumerate(history, 1):
            history_lines.append(f"Attempt {idx}:")
            history_lines.append(f"SQL: {item.get('sql', '')}")
            history_lines.append(f"Error: {item.get('error', '')}")
            history_lines.append("")
    else:
        history_lines.append(f"Failed SQL: {failing_sql}")
        history_lines.append(f"Database Engine Error: {error_message}")

    history_str = "\n".join(history_lines)

    prompt = f"""You are an expert SQL debugger. Fix a failing SQLite query using the execution traceback and prior failed attempts.

Input:
Question: {question}
Database Schema:
{schema_ddl}
Evidence: {evidence_text}

Failure Traceback & History:
{history_str}

Task: Review the execution error, schema, and Domain Evidence carefully:
1. If the failure is an EMPTY RESULT SET (0 rows returned): The WHERE filter conditions or table JOINs are too restrictive, or string comparisons failed due to dirty formatting. Relax the string filters using `LOWER(col) LIKE LOWER('%val%')` or `col LIKE '%val%'`, check column values, remove redundant filters, and ensure proper foreign key joins.
2. If syntax or engine error: Fix ambiguous column names, missing table JOINs, incorrect column names, or incorrect grouping.
3. Domain Evidence is absolute ground truth: Maintain required formulas and mappings. Produce a corrected SQLite query. Do not include a trailing semicolon.

Output (JSON only):
{{
  "chain_of_thought_reasoning": "Identify the exact root cause of the error or empty set, and how the fix resolves it.",
  "SQL": "Your corrected single SQLite query string."
}}"""
    return prompt


def build_topology_refiner_prompt(
    question: str,
    schema_ddl: str,
    current_graph_json: Dict[str, Any],
    failed_node_id: int,
    failed_sub_question: str,
    failure_reason: str,
    evidence: Optional[str] = None,
) -> str:
    """Builds C.5 Topology Refiner prompt to revise the DAG when execution fails at a node."""
    evidence_text = evidence if evidence else "None"
    graph_str = json.dumps(current_graph_json, indent=2)

    prompt = f"""You are an expert workflow planner. Your task is to revise a task decomposition graph that has failed during execution.

Input:
Original User Question: {question}
Database Schema:
{schema_ddl}
Evidence: {evidence_text}

Current Decomposition Graph (JSON):
{graph_str}

Execution Failure:
• The plan failed at Node {failed_node_id}.
• Sub-question for this node: "{failed_sub_question}"
• Reason for failure: "{failure_reason}"

Your Task: Analyze the failure and the overall graph, then propose a corrected version of the graph in JSON format.

Revision Rules:
• 1. Localize Changes: Make the minimum necessary changes to fix the issue. Focus on the area around the failed node.
• 2. Allowed Operations:
  - Rephrase a node: Modify the 'question' of a node to be clearer or more specific.
  - Decompose a node: Replace a single failed node with two or more simpler nodes. Ensure you correctly wire the new dependencies.
  - Add a node: Add a new intermediate step if a prerequisite was missing.
  - Rewire edges: Change the dependencies (edges) if the data flow was incorrect.
• 3. Preserve Completed Nodes: Do NOT modify nodes that have already executed successfully (i.e., nodes that are dependencies of the failed node).
• 4. Maintain Graph Integrity: The output must be a valid Directed Acyclic Graph (DAG). Do not introduce cycles.
• 5. Root Node: The root node must remain id: 0 and represent the final answer.
• 6. Output Format: Your output MUST be only the complete, revised graph in JSON format. Do not include any other text or explanations.

Output (JSON only):
{{
  "nodes": [
    {{"id": 1, "question": "..."}},
    {{"id": 0, "question": "..."}}
  ],
  "edges": [
    [0, 1]
  ]
}}"""
    return prompt
