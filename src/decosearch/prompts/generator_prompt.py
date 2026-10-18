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

MANDATORY SQLite EXECUTION RULES:
• 1. The Hint is GROUND TRUTH: If the hint provides a mapping (e.g., 'Active' means status=1) or specifies that a value belongs to a column (e.g., 'Shanghai is a name of location' means `location = 'Shanghai'`), map column names accurately to the schema and filter accordingly. Do not deviate from the hint.
• 2. Case-Insensitivity: SQLite is case-sensitive for string comparisons. Use LOWER() on columns and filter values (e.g., LOWER(city) = LOWER('London')) or LIKE for all string filters unless the hint specifies otherwise.
• 3. Joins: Use explicit JOIN ... ON syntax.
• 4. Name vs ID: Always prefer using the name column over the id column unless the question or hint explicitly asks for ID.
• 5. Null Handling: Be mindful of NULL values in your logic, especially in aggregations and comparisons.
• 6. Column Precision: Make sure you only output the information that is asked in the question. Do not include unrequested columns.
• 7. No Trailing Semicolon: Do not add multiple statements.

Output: Please respond with a JSON object structured as follows:
{{
  "chain_of_thought_reasoning": "Brief explanation of table joins and filter logic.",
  "SQL": "Your single SQLite query string."
}}

Take a deep breath and think step by step to find the correct SQLite query."""
    return prompt
