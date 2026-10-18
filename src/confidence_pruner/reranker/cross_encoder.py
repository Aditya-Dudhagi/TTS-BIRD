"""Cross-Encoder Re-ranking module for token-aware calibrated table scoring."""

from abc import ABC, abstractmethod
import math
import re
from typing import Dict, List, Optional, Tuple

from confidence_pruner.schema.models import DatabaseSchema, TableMetadata


STOP_WORDS = {
    "list", "show", "find", "get", "all", "the", "of", "in", "and", "or",
    "for", "to", "what", "is", "are", "with", "where", "by", "from", "each",
}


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
        miniaturized_reps: Optional[Dict[str, str]] = None,
    ) -> Dict[str, float]:
        """Scores each table in table_names against the query using miniaturized serialization templates.
        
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
            
            # Prefer precomputed miniaturized template
            if miniaturized_reps and name in miniaturized_reps:
                rep = miniaturized_reps[name]
            else:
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
        """Fallback representation when miniaturized templates are not pre-generated."""
        pks = [c.name for c in table.columns if c.is_primary_key]
        fks = schema.get_fk_neighbors(table.name)
        fk_strs = [f"{neighbor} via ({fk.from_column}->{fk.to_column})" for neighbor, fk in fks[:4]]
        
        cols = []
        for c in table.columns:
            c_text = f"{c.name} ({c.data_type})"
            if c.description:
                c_text += f": {c.description}"
            cols.append(c_text)
        
        desc_str = f" -- {table.description}" if table.description else ""
        pk_str = ", ".join(pks) if pks else "None"
        fk_str = "; ".join(fk_strs) if fk_strs else "None"
        cols_str = ", ".join(cols) if cols else "None"
        
        return f"Table: [{table.name}{desc_str}] | PK: [{pk_str}] | FK: [{fk_str}] | Relevant Columns: [{cols_str}]"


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
        scores = []
        for logit in logits:
            val = float(logit) / self.temperature
            prob = 1.0 / (1.0 + math.exp(-val))
            scores.append(prob)
        return scores


class CalibratedLexicalCrossEncoder(BaseCrossEncoderReranker):
    """Token-aware semantic & lexical cross-scoring engine with sigmoid calibration.
    
    Parses miniaturized templates directly:
    Table: [Name] | PK: [Keys] | FK: [Keys] | Relevant Columns: [Cols]
    """

    SYNONYMS = {
        "customer": ["client", "user", "account"],
        "client": ["customer", "user", "account"],
        "spend": ["payment", "revenue", "amount", "total", "invoice", "paid"],
        "cost": ["price", "fee", "charge", "amount"],
        "churn": ["cancel", "cancellation", "churned", "inactive"],
        "product": ["merchandise", "item", "sku", "good"],
    }

    def __init__(self, temperature: float = 1.2):
        self.temperature = temperature

    def score_pairs(self, pairs: List[Tuple[str, str]]) -> List[float]:
        scores = []
        for query, doc in pairs:
            raw_logit = self._compute_token_cross_score(query, doc)
            prob = 1.0 / (1.0 + math.exp(-raw_logit / self.temperature))
            scores.append(prob)
        return scores

    def _compute_token_cross_score(self, query: str, doc: str) -> float:
        """Token-level cross-interaction scoring on miniaturized serialization template."""
        all_words = [w.lower() for w in re.findall(r"\w+", query) if len(w) > 1]
        q_tokens = [w for w in all_words if w not in STOP_WORDS]
        if not q_tokens:
            q_tokens = all_words or ["query"]

        doc_lower = doc.lower()

        table_part = ""
        cols_part = ""
        if "table:" in doc_lower:
            parts = doc_lower.split("|")
            for p in parts:
                p_clean = p.strip()
                if p_clean.startswith("table:"):
                    table_part = p_clean
                elif "columns:" in p_clean:
                    cols_part = p_clean
        else:
            table_part = doc_lower
            cols_part = doc_lower

        match_count = 0.0
        matched_tokens = 0

        for tok in q_tokens:
            # Generate stem candidates (e.g. emails -> email, dates -> date)
            stems = {tok}
            if tok.endswith("s") and len(tok) > 3:
                stems.add(tok[:-1])
            if tok.endswith("es") and len(tok) > 4:
                stems.add(tok[:-2])
            
            # Add semantic synonyms
            syns = self.SYNONYMS.get(tok, [])
            for syn in syns:
                stems.add(syn)

            # Check matches across sections
            matched = False
            for term in stems:
                if term in table_part:
                    match_count += 3.5
                    matched = True
                    break
                elif term in cols_part:
                    match_count += 2.5
                    matched = True
                    break
                elif term in doc_lower:
                    match_count += 1.2
                    matched = True
                    break

            if matched:
                matched_tokens += 1

        # Exact query match check
        exact_bonus = 2.0 if query.lower() in doc_lower else 0.0

        term_coverage = matched_tokens / len(q_tokens)
        
        # Logit calculation centered around decision boundary
        raw_logit = (match_count * 0.9) + (term_coverage * 3.0) + exact_bonus - 2.8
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

    try:
        import sentence_transformers  # noqa: F401
        return SentenceTransformerCrossEncoderReranker(
            model_name=model_name or "BAAI/bge-reranker-large"
        )
    except (ImportError, Exception):
        return CalibratedLexicalCrossEncoder()
