"""Intra-Table Column Pruning (Step 2.5) with Structural Key Immunity."""

import re
from typing import Dict, List, Optional, Set, Tuple
import numpy as np

from confidence_pruner.schema.models import ColumnMetadata, DatabaseSchema, TableMetadata
from confidence_pruner.search.dense_retriever import BaseDenseRetriever, FastSemanticDenseRetriever
from confidence_pruner.types import ColumnPruningResult


class ColumnPruner:
    """Micro-retrieval engine that strips irrelevant columns to fit 512-token Cross-Encoder limits.
    
    Guarantees:
    1. Structural Immunity: Primary Keys (PK) and Foreign Keys (FK) are NEVER pruned.
    2. Dynamic Threshold: Retains all non-key columns with similarity > threshold (default 0.30).
    3. Miniaturized Serialization Template: Eliminates SQL DDL token noise.
    """

    def __init__(
        self,
        schema: DatabaseSchema,
        similarity_threshold: float = 0.30,
        dense_retriever: Optional[BaseDenseRetriever] = None,
    ):
        self.schema = schema
        self.similarity_threshold = similarity_threshold
        self.dense_retriever = dense_retriever or FastSemanticDenseRetriever(schema)

    def prune_table_columns(
        self,
        query: str,
        table_name: str,
    ) -> ColumnPruningResult:
        """Prunes non-key columns from a single table while granting immunity to PK and FK."""
        table = self.schema.get_table(table_name)
        if not table:
            return ColumnPruningResult(table_name=table_name)

        # 1. Identify structurally immune Primary Keys and Foreign Keys
        pk_columns = self._get_primary_keys(table)
        fk_columns, fk_representations = self._get_foreign_keys(table)
        immune_column_names: Set[str] = set(pk_columns).union(set(fk_columns))

        # 2. Identify candidate non-key columns for semantic scoring
        non_key_columns = [
            c for c in table.columns if c.name not in immune_column_names
        ]

        relevant_columns: List[str] = []
        pruned_columns: List[str] = []
        similarities: Dict[str, float] = {}

        if non_key_columns:
            col_docs = [self._format_column_doc(c) for c in non_key_columns]
            query_emb = self.dense_retriever._encode_texts([query])  # (1, D)
            col_embs = self.dense_retriever._encode_texts(col_docs)   # (C, D)
            sim_scores = np.dot(col_embs, query_emb.T).flatten()

            # Query token check for exact phrase/identifier match boost
            q_lower = query.lower()
            q_tokens = set(re.findall(r"[a-zA-Z0-9]+", q_lower))

            for col, score in zip(non_key_columns, sim_scores):
                s = float(score)
                # Boost if column name appears directly in query
                if col.name.lower() in q_lower:
                    s = max(s, 0.85)
                else:
                    # Token-level overlap boost (handles plurals/singulars, e.g. 'renewal_date' vs 'renewal dates')
                    col_tokens = set(re.findall(r"[a-zA-Z0-9]+", col.name.lower()))
                    if any(
                        t in q_tokens or (t + "s") in q_tokens or (t.rstrip("s") in q_tokens)
                        for t in col_tokens
                        if len(t) > 2
                    ):
                        s = max(s, 0.75)

                similarities[col.name] = round(s, 4)

                # Dynamic Threshold check (No static c)
                if s >= self.similarity_threshold:
                    col_str = f"{col.name} ({col.data_type})"
                    if col.description:
                        col_str += f": {col.description}"
                    relevant_columns.append(col_str)
                else:
                    pruned_columns.append(col.name)

        # 3. Construct Miniaturized Serialization Template:
        # Table: [Name] | PK: [Keys] | FK: [Keys] | Relevant Columns: [Cols]
        miniaturized_text = self._build_miniaturized_template(
            table_name=table.name,
            pk_columns=pk_columns,
            fk_representations=fk_representations,
            relevant_columns=relevant_columns,
        )

        return ColumnPruningResult(
            table_name=table.name,
            primary_keys=pk_columns,
            foreign_keys=fk_representations,
            relevant_columns=relevant_columns,
            pruned_columns=pruned_columns,
            miniaturized_text=miniaturized_text,
            column_similarities=similarities,
        )

    def prune_all(
        self,
        query: str,
        table_names: List[str],
    ) -> Dict[str, ColumnPruningResult]:
        """Runs column pruning for all candidate tables."""
        return {
            name: self.prune_table_columns(query, name)
            for name in table_names
            if self.schema.get_table(name) is not None
        }

    def _get_primary_keys(self, table: TableMetadata) -> List[str]:
        """Extracts primary key column names."""
        pks = [c.name for c in table.columns if c.is_primary_key]
        if not pks:
            # Fallback heuristic: check if '<table_name>_id' or 'id' exists
            for c in table.columns:
                if c.name.lower() in ("id", f"{table.name.lower()}_id"):
                    pks.append(c.name)
                    break
        return pks

    def _get_foreign_keys(self, table: TableMetadata) -> Tuple[List[str], List[str]]:
        """Extracts foreign key column names and their target table representations."""
        fk_cols: List[str] = []
        fk_reps: List[str] = []

        # Outgoing and incoming foreign keys from schema
        for fk in self.schema.foreign_keys:
            if fk.from_table.lower() == table.name.lower():
                fk_cols.append(fk.from_column)
                fk_reps.append(f"{fk.from_column} -> {fk.to_table}.{fk.to_column}")
            elif fk.to_table.lower() == table.name.lower():
                fk_cols.append(fk.to_column)
                fk_reps.append(f"{fk.to_column} <- {fk.from_table}.{fk.from_column}")

        # Also inspect column-level metadata
        for c in table.columns:
            if c.is_foreign_key and c.foreign_key_to and c.name not in fk_cols:
                fk_cols.append(c.name)
                fk_reps.append(f"{c.name} -> {c.foreign_key_to}")

        return list(dict.fromkeys(fk_cols)), list(dict.fromkeys(fk_reps))

    def _format_column_doc(self, col: ColumnMetadata) -> str:
        parts = [col.name, f"({col.data_type})"]
        if col.description:
            parts.append(col.description)
        if col.sample_values:
            parts.append(f"examples: {', '.join(col.sample_values[:2])}")
        return " ".join(parts)

    def _build_miniaturized_template(
        self,
        table_name: str,
        pk_columns: List[str],
        fk_representations: List[str],
        relevant_columns: List[str],
    ) -> str:
        """Builds clean, low-token template highlighting graph connections:
        Table: [Name] | PK: [Keys] | FK: [Keys] | Relevant Columns: [Cols]
        """
        pk_str = ", ".join(pk_columns) if pk_columns else "None"
        fk_str = ", ".join(fk_representations) if fk_representations else "None"
        cols_str = ", ".join(relevant_columns) if relevant_columns else "None"

        return f"Table: [{table_name}] | PK: [{pk_str}] | FK: [{fk_str}] | Relevant Columns: [{cols_str}]"
