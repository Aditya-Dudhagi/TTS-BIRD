"""Sparse retrieval using BM25 for schema search."""

import re
from typing import Dict, List, Optional, Tuple
from rank_bm25 import BM25Okapi

from confidence_pruner.schema.models import DatabaseSchema, TableMetadata


def tokenize_identifier(text: str) -> List[str]:
    """Tokenizes text, expanding snake_case and camelCase identifiers."""
    # Split camelCase
    s1 = re.sub("(.)([A-Z][a-z]+)", r"\1_\2", text)
    s2 = re.sub("([a-z0-9])([A-Z])", r"\1_\2", s1).lower()
    # Split on non-alphanumeric characters
    tokens = [t for t in re.split(r"[^a-zA-Z0-9]+", s2) if t]
    return tokens


class BM25SchemaRetriever:
    """Sparse retriever for database schema tables using BM25."""

    def __init__(self, schema: DatabaseSchema):
        self.schema = schema
        self.table_names: List[str] = list(schema.tables.keys())
        self.corpus: List[List[str]] = []
        self._build_index()

    def _build_index(self) -> None:
        """Constructs the BM25 token corpus from schema table documents."""
        self.corpus = []
        for name in self.table_names:
            table = self.schema.tables[name]
            doc_tokens = self._table_to_tokens(table)
            self.corpus.append(doc_tokens)
        
        self.bm25 = BM25Okapi(self.corpus)

    def _table_to_tokens(self, table: TableMetadata) -> List[str]:
        """Converts a TableMetadata object into token list, giving weight to table name and columns."""
        tokens: List[str] = []
        # Table name with heavy weighting (repeated 3x)
        name_tokens = tokenize_identifier(table.name)
        tokens.extend(name_tokens * 3)
        tokens.append(table.name.lower())

        # Description
        if table.description:
            tokens.extend(tokenize_identifier(table.description))

        # Column names (repeated 2x) and descriptions
        for col in table.columns:
            col_tokens = tokenize_identifier(col.name)
            tokens.extend(col_tokens * 2)
            tokens.append(col.name.lower())
            if col.description:
                tokens.extend(tokenize_identifier(col.description))

        return tokens

    def retrieve(
        self, query: str, top_k: Optional[int] = None
    ) -> List[Tuple[str, float, int]]:
        """Retrieves ranked tables for query.
        
        Returns:
            List of (table_name, bm25_score, rank_1_indexed)
        """
        if not self.table_names:
            return []
            
        k = top_k or len(self.table_names)
        query_tokens = tokenize_identifier(query)
        if not query_tokens:
            query_tokens = query.lower().split()

        scores = self.bm25.get_scores(query_tokens)
        
        # Sort by score descending
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        
        results: List[Tuple[str, float, int]] = []
        for rank, idx in enumerate(ranked_indices[:k], start=1):
            results.append((self.table_names[idx], float(scores[idx]), rank))
            
        return results
