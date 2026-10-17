"""Cross-Encoder Re-ranking module for token-aware calibrated table scoring."""

from abc import ABC, abstractmethod
import math
import re
from typing import Dict, List, Optional, Tuple

from confidence_pruner.schema.models import DatabaseSchema, TableMetadata


class BaseCrossEncoderReranker(ABC):
    """Abstract base class for Cross-Encoder table rerankers."""

    @abstractmethod
    def score_pairs(self, pairs: List[Tuple[str, str]]) -> List[float]:
        """Scores pairs of (query, table_representation), returning calibrated probabilities in [0.0, 1.0]."""
        pass

    def rerank_tables(
        self,
        query: str,
        table_names: List[str],
        schema: DatabaseSchema,
    ) -> Dict[str, float]:
        """Scores each table in table_names against the query.
        
        Returns:
            Dict mapping table_name -> calibrated score in [0.0, 1.0]
        """
        if not table_names:
            return {}

        pairs: List[Tuple[str, str]] = []
        valid_tables: List[str] = []

        for name in table_names:
            table = schema.get_table(name)
            if not table:
                continue
            rep = self._format_table_representation(table, schema)
            pairs.append((query, rep))
            valid_tables.append(name)

        if not pairs:
            return {}

        raw_scores = self.score_pairs(pairs)
        return {name: round(float(score), 4) for name, score in zip(valid_tables, raw_scores)}

    def _format_table_representation(
        self, table: TableMetadata, schema: DatabaseSchema
    ) -> str:
        """Constructs rich contextual representation of table including columns and FK relationships."""
        lines = [f"Table: {table.name}"]
        if table.description:
            lines.append(f"Description: {table.description}")

        cols = []
        for col in table.columns:
            c_text = f"{col.name} ({col.data_type})"
            if col.description:
                c_text += f" - {col.description}"
            cols.append(c_text)
        lines.append(f"Columns: {', '.join(cols)}")

        # Add foreign key context
        fks = schema.get_fk_neighbors(table.name)
        if fks:
            fk_strs = [
                f"{neighbor} via ({fk.from_column} -> {fk.to_column})"
                for neighbor, fk in fks[:4]
            ]
            lines.append(f"Foreign Keys: {'; '.join(fk_strs)}")

        return "\n".join(lines)


class SentenceTransformerCrossEncoderReranker(BaseCrossEncoderReranker):
    """Reranker using HuggingFace / sentence-transformers CrossEncoder (e.g. BAAI/bge-reranker-large)."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-large",
        temperature: float = 1.0,
    ):
        try:
            from sentence_transformers import CrossEncoder
            self.model = CrossEncoder(model_name)
        except ImportError as e:
            raise ImportError(
                "sentence-transformers is required for SentenceTransformerCrossEncoderReranker. "
                "Install it with: pip install sentence-transformers"
            ) from e
        self.temperature = temperature

    def score_pairs(self, pairs: List[Tuple[str, str]]) -> List[float]:
        logits = self.model.predict(pairs, show_progress_bar=False)
        # Apply sigmoid calibration
        scores = []
        for logit in logits:
            val = float(logit) / self.temperature
            prob = 1.0 / (1.0 + math.exp(-val))
            scores.append(prob)
        return scores


class CalibratedLexicalCrossEncoder(BaseCrossEncoderReranker):
    """Token-aware semantic & lexical cross-scoring engine with sigmoid calibration.
    
    Provides highly calibrated scores [0.0, 1.0] without GPU or neural weight downloads.
    """

    def __init__(self, temperature: float = 1.2):
        self.temperature = temperature

    def score_pairs(self, pairs: List[Tuple[str, str]]) -> List[float]:
        scores = []
        for query, doc in pairs:
            raw_logit = self._compute_token_cross_score(query, doc)
            # Sigmoid calibration: 1 / (1 + exp(-logit / T))
            prob = 1.0 / (1.0 + math.exp(-raw_logit / self.temperature))
            scores.append(prob)
        return scores

    def _compute_token_cross_score(self, query: str, doc: str) -> float:
        """Token-level cross-interaction scoring."""
        q_tokens = [w.lower() for w in re.findall(r"\w+", query) if len(w) > 1]
        if not q_tokens:
            return -2.0

        doc_lower = doc.lower()
        lines = doc_lower.split("\n")
        table_line = lines[0] if len(lines) > 0 else ""
        col_line = lines[2] if len(lines) > 2 else ""

        match_count = 0
        exact_phrase_bonus = 0.0

        for tok in q_tokens:
            # Table name match gets strong positive logit
            if tok in table_line:
                match_count += 3.0
            # Column match
            elif tok in col_line:
                match_count += 1.8
            # General doc match
            elif tok in doc_lower:
                match_count += 0.8

        # Exact phrase check
        if query.lower() in doc_lower:
            exact_phrase_bonus += 2.0

        # Coverage ratio of query terms
        term_coverage = sum(1 for t in q_tokens if t in doc_lower) / len(q_tokens)
        
        # Logit calculation centered around zero:
        # High match -> logit > 2.0 (prob > 0.85)
        # Moderate match -> logit ~ 0.5 (prob ~ 0.6)
        # Low/no match -> logit < -2.0 (prob < 0.15)
        raw_logit = (match_count * 0.8) + (term_coverage * 2.5) + exact_phrase_bonus - 3.2
        return raw_logit


def create_cross_encoder_reranker(
    backend: str = "auto",
    model_name: Optional[str] = None,
) -> BaseCrossEncoderReranker:
    """Factory creating appropriate cross-encoder reranker."""
    if backend == "sentence_transformers":
        return SentenceTransformerCrossEncoderReranker(
            model_name=model_name or "BAAI/bge-reranker-large"
        )
    elif backend == "fast" or backend == "mock":
        return CalibratedLexicalCrossEncoder()

    # "auto" mode: check if sentence_transformers is available
    try:
        import sentence_transformers  # noqa: F401
        return SentenceTransformerCrossEncoderReranker(
            model_name=model_name or "BAAI/bge-reranker-large"
        )
    except (ImportError, Exception):
        return CalibratedLexicalCrossEncoder()
