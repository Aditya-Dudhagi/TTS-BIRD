"""C.3 Direct SQL Generator prompt construction for SQLite dialect."""

from typing import Optional


def build_generator_prompt(
    question: str,
    schema_ddl: str,
    evidence: Optional[str] = None,
    db_type: str = "SQLite",
) -> str:
    """Builds the C.3 Single-Pass Direct SQL generation prompt for SQLite."""
    evidence_text = evidence if evidence else "None provided."

    prompt = f"""You are an expert SQL generator. Below, you are presented with a database schema and a question. Your task is to read the schema, understand the question, and generate a valid {db_type} query to answer the question.

Input:
Database Schema:
{schema_ddl}

Question: {question}

Hint (Evidence): {evidence_text}

MANDATORY BIRD EXECUTION RULES:
• 1. The Hint is GROUND TRUTH: The Hint (Evidence) is a strict requirement and absolute ground truth.
  - If the hint states that X is a name of Y (e.g., 'Shanghai is a name of location'), you MUST filter on the column corresponding to Y (e.g., `LOWER(location) = LOWER('Shanghai')` or `location LIKE '%Shanghai%'`). Never filter on a different column (like country) when the hint explicitly names the attribute/column.
  - If the hint provides a value mapping (e.g., 'Active' means status = 1) or formula (e.g., rate = A / B), you MUST use it exactly as specified. Do not deviate from the hint.
• 2. Case-Insensitivity & Fuzzy Matching (Prevent Empty Sets): SQLite is case-sensitive for string comparisons and benchmark tables frequently contain dirty formatting or slight naming discrepancies. ALWAYS use case-insensitive and partial string matching:
  - ALWAYS use `LOWER(col) = LOWER('val')` OR `LOWER(col) LIKE LOWER('%val%')` / `col LIKE '%val%'` for all string filters.
  - NEVER use raw case-sensitive equality `col = 'Val'`.
• 3. Joins: Use explicit JOIN ... ON syntax matching foreign keys.
• 4. Name vs ID: Always prefer using the name column over the id column unless the question or hint explicitly asks for ID.
• 5. Deduplication: Always use `DISTINCT` when selecting entity attributes, names, URLs, or years joined across tables to prevent duplicate rows.
• 6. Null Handling: Be mindful of NULL values in your logic, especially in aggregations, divisions, and comparisons.
• 7. Column Precision: Ensure your query returns all requested columns and nothing extra.
• 8. No Trailing Semicolon: Do not add multiple statements.

Output: Please respond with a JSON object structured as follows:
{{
  "chain_of_thought_reasoning": "Brief explanation of column mappings from hint and joins.",
  "SQL": "Your single {db_type} query string."
}}

Take a deep breath and think step by step to find the correct {db_type} query."""
    return prompt

