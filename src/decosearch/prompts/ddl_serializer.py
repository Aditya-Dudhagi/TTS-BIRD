"""Context Ingestion & Dynamic DDL Prompt Construction (Stage 1).

Serializes the pruned winning Subgraph S_1 into standardized SQLite Partial DDL,
strictly omitting columns pruned in Step 2.5 of Component 1.
"""

from typing import Dict, List, Optional
from confidence_pruner.schema.models import DatabaseSchema, TableMetadata
from confidence_pruner.types import ColumnPruningResult, PruningResult


class SQLiteDDLSerializer:
    """Generates clean SQLite-dialect Partial DDL from Component 1's pruned schema."""

    @classmethod
    def serialize_pruned_subgraph(
        cls,
        schema: DatabaseSchema,
        pruning_result: PruningResult,
        evidence: Optional[str] = None,
    ) -> str:
        """Constructs the SQLite DDL prompt containing only the surviving tables and surviving columns."""
        # Surviving tables from winning subgraph S_1 (or selected_tables)
        if pruning_result.primary_subgraph and pruning_result.primary_subgraph.tables:
            table_names = pruning_result.primary_subgraph.tables
        else:
            table_names = pruning_result.selected_tables

        lines = []
        if evidence:
            lines.append(
                f"/* =========================================================================\n"
                f"   CRITICAL DOMAIN EVIDENCE & BUSINESS LOGIC (GROUND TRUTH):\n"
                f"   {evidence}\n"
                f"   ========================================================================= */"
            )
        lines.append("/* Database Schema (SQLite dialect, pruned to candidate subgraph): */")

        # For each surviving table, filter to surviving columns
        for t_name in table_names:
            table = schema.get_table(t_name)
            if not table:
                continue

            col_pruning: Optional[ColumnPruningResult] = pruning_result.column_pruning.get(t_name)
            
            # Determine which columns to include in DDL
            if col_pruning:
                # Primary keys + Foreign keys + Relevant columns (pruned columns are omitted!)
                immune_keys = set(col_pruning.primary_keys)
                for fk_str in col_pruning.foreign_keys:
                    col_name = fk_str.split("->")[0].split("<-")[0].strip()
                    immune_keys.add(col_name)

                # Extract relevant column base names
                rel_col_names = {c.split()[0].split("(")[0].strip() for c in col_pruning.relevant_columns}
                surviving_names = immune_keys.union(rel_col_names)

                surviving_cols = [c for c in table.columns if c.name in surviving_names]
            else:
                surviving_cols = table.columns

            col_defs = []
            for col in surviving_cols:
                col_type = col.data_type.upper() if col.data_type else "TEXT"
                line = f"  {col.name} {col_type}"
                if col.is_primary_key:
                    line += " PRIMARY KEY"
                if col.description:
                    line += f" /* {col.description} */"
                col_defs.append(line)

            body = ",\n".join(col_defs)
            lines.append(f"CREATE TABLE {t_name} (\n{body}\n);")

        # Foreign Key constraints among surviving tables
        table_set = {t.lower() for t in table_names}
        relevant_fks = [
            fk for fk in schema.foreign_keys
            if fk.from_table.lower() in table_set and fk.to_table.lower() in table_set
        ]

        if relevant_fks:
            lines.append("\n/* Foreign Key Relationships: */")
            for fk in relevant_fks:
                lines.append(
                    f"-- {fk.from_table}.{fk.from_column} REFERENCES {fk.to_table}({fk.to_column})"
                )

        if evidence:
            lines.append(f"\n/* Ground Truth Evidence / Hint: */\n/* {evidence} */")

        return "\n\n".join(lines)
