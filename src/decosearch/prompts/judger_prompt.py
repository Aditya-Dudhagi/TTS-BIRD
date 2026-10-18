"""C.1 Judger Prompt construction for query complexity routing."""

from typing import Optional


def build_judger_prompt(
    question: str,
    schema_ddl: str,
    evidence: Optional[str] = None,
) -> str:
    """Builds the C.1 Zero-Shot Judger prompt following the paper specification."""
    evidence_block = f"\nEvidence / Hint: {evidence}" if evidence else ""

    prompt = f"""You are an expert SQL architect and query planner. Your job is to analyze a natural language question and a database schema to decide if the question should be decomposed into multiple sub-questions or if it can be solved reliably with a single direct SQL query.

STRATEGY: PREFER DIRECT SQL
Empirical analysis shows that our Direct SQL path is highly accurate. Decomposition should be used ONLY as a "Heavy Lifting" tool for logic that cannot be reliably expressed in a single pass.

1. When to choose Direct SQL (needs_decomposition: false):
• Standard Relational Lookups: Even with 2–4 joins, a single query is usually best.
• Simple Filters & Mappings: Using values from the Hint to filter columns.
• Standard Aggregations: SUM, AVG, COUNT, MAX/MIN per group.
• Basic Subqueries: WHERE id IN (SELECT ...) or simple CTEs.

2. When to choose Decomposition (needs_decomposition: true):
• Conflicting Aggregation Grains: Asking for a detail and a scalar at once (e.g., "List all students AND the average score").
• Extreme Join Complexity: Joining ≥5 tables where the path is highly ambiguous.
• Complex Multi-Phase Reasoning: When Step 2 depends on a mathematical result from Step 1 that must be calculated first (e.g., "Find the top earner, then find all their transactions").
• Evidence-Driven Fork: If the Hint specifies a formula or complex mapping that makes a single query extremely nested and error-prone.

Input:
Database Schema:
{schema_ddl}

Natural Language Question: {question}{evidence_block}

Task: Your task is to analyze the question and schema. Decide if the question NEEDS to be decomposed.
Output: Respond with a JSON object. Only output the JSON object. Do not include any other text or markdown formatting.
{{
  "needs_decomposition": true/false,
  "reasoning": "A brief explanation of your decision based on the criteria (simplicity, JOINs, logical steps)."
}}

Now, take a deep breath, and think step by step to make your decision."""
    return prompt
