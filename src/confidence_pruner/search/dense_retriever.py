"""Dense Bi-Encoder retriever supporting local models (BGE-M3, MiniLM), OpenAI, and fast semantic fallback."""

from abc import ABC, abstractmethod
import math
import os
from typing import Dict, List, Optional, Tuple
import zlib
import numpy as np

from confidence_pruner.schema.models import DatabaseSchema, TableMetadata


class BaseDenseRetriever(ABC):
    """Abstract base class for dense semantic retrievers."""

    def __init__(self, schema: DatabaseSchema):
        self.schema = schema
        self.table_names: List[str] = list(schema.tables.keys())
        self.table_docs: List[str] = [
            schema.tables[name].to_document_text() for name in self.table_names
        ]
        self.table_embeddings: Optional[np.ndarray] = None
        self._index_tables()

    @abstractmethod
    def _encode_texts(self, texts: List[str]) -> np.ndarray:
        """Encodes texts into L2-normalized embedding matrix (N, D)."""
        pass

    def _index_tables(self) -> None:
        """Precomputes embeddings for all tables in the schema."""
        if self.table_docs:
            self.table_embeddings = self._encode_texts(self.table_docs)
        else:
            self.table_embeddings = np.empty((0, 1))

    def retrieve(
        self, query: str, top_k: Optional[int] = None
    ) -> List[Tuple[str, float, int]]:
        """Dense semantic retrieval via cosine similarity.
        
        Returns:
            List of (table_name, similarity_score, rank_1_indexed)
        """
        if self.table_embeddings is None or len(self.table_names) == 0:
            return []

        k = top_k or len(self.table_names)
        query_emb = self._encode_texts([query])  # (1, D)
        
        # Cosine similarity (since embeddings are L2 normalized, dot product = cosine sim)
        similarities = np.dot(self.table_embeddings, query_emb.T).flatten()  # (N,)
        
        ranked_indices = np.argsort(-similarities)
        results: List[Tuple[str, float, int]] = []
        for rank, idx in enumerate(ranked_indices[:k], start=1):
            results.append((self.table_names[idx], float(similarities[idx]), rank))
            
        return results


class FastSemanticDenseRetriever(BaseDenseRetriever):
    """Lightweight, deterministic semantic embedder using character/word n-grams and concept lexicons.
    
    Zero dependencies beyond numpy; ideal for offline execution, unit tests, and fast routing.
    """

    # Domain synonyms commonly found in enterprise databases
    SEMANTIC_SYNONYMS = {
        "churn": ["cancel", "cancellation", "churned", "inactive", "attrition", "unsubscribe"],
        "cancellation": ["churn", "cancel", "inactive", "terminated"],
        "client": ["user", "customer", "account", "client_id"],
        "customer": ["user", "client", "buyer", "account"],
        "spend": ["payment", "revenue", "amount", "total", "invoice", "paid", "bill"],
        "revenue": ["spend", "income", "sales", "earnings", "invoice", "amount"],
        "cost": ["price", "expense", "fee", "charge"],
        "item": ["product", "sku", "good", "merchandise"],
        "order": ["purchase", "transaction", "checkout"],
    }

    def __init__(self, schema: DatabaseSchema, dim: int = 128):
        self.dim = dim
        super().__init__(schema)

    def _encode_texts(self, texts: List[str]) -> np.ndarray:
        embeddings = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            embeddings[i] = self._embed_single(text)
        return embeddings

    def _embed_single(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        words = text.lower().split()
        
        # Expand words with semantic synonyms
        expanded_words = list(words)
        for w in words:
            clean_w = "".join(c for c in w if c.isalnum())
            for key, syns in self.SEMANTIC_SYNONYMS.items():
                if clean_w == key:
                    expanded_words.extend(syns)
                elif clean_w in syns:
                    expanded_words.append(key)
        
        for word in expanded_words:
            # Word hash bucket (deterministic cross-platform CRC32)
            h = zlib.crc32(word.encode("utf-8")) % self.dim
            vec[h] += 1.0
            
            # Character trigrams for morphological robustness
            if len(word) >= 3:
                for j in range(len(word) - 2):
                    tri = word[j : j + 3]
                    h_tri = zlib.crc32(tri.encode("utf-8")) % self.dim
                    vec[h_tri] += 0.3
                    
        # L2 normalization
        norm = np.linalg.norm(vec)
        if norm > 1e-9:
            vec /= norm
        return vec


class SentenceTransformerDenseRetriever(BaseDenseRetriever):
    """Dense retriever powered by local SentenceTransformers (e.g. BAAI/bge-m3)."""

    def __init__(self, schema: DatabaseSchema, model_name: str = "BAAI/bge-m3"):
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_name)
        except ImportError as e:
            raise ImportError(
                "sentence-transformers is required to use SentenceTransformerDenseRetriever. "
                "Install it with: pip install sentence-transformers"
            ) from e
        super().__init__(schema)

    def _encode_texts(self, texts: List[str]) -> np.ndarray:
        embs = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(embs, dtype=np.float32)


class OpenAIDenseRetriever(BaseDenseRetriever):
    """Dense retriever powered by OpenAI Embeddings API (text-embedding-3-small)."""

    def __init__(
        self,
        schema: DatabaseSchema,
        model_name: str = "text-embedding-3-small",
        api_key: Optional[str] = None,
    ):
        try:
            from openai import OpenAI
            key = api_key or os.getenv("OPENAI_API_KEY")
            if not key:
                raise ValueError("OpenAI API key must be provided or set in OPENAI_API_KEY")
            self.client = OpenAI(api_key=key)
            self.model_name = model_name
        except ImportError as e:
            raise ImportError("openai is required to use OpenAIDenseRetriever.") from e
        super().__init__(schema)

    def _encode_texts(self, texts: List[str]) -> np.ndarray:
        resp = self.client.embeddings.create(input=texts, model=self.model_name)
        embs = [d.embedding for d in resp.data]
        arr = np.array(embs, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return arr / norms


def create_dense_retriever(
    schema: DatabaseSchema,
    backend: str = "auto",
    model_name: Optional[str] = None,
) -> BaseDenseRetriever:
    """Factory creating appropriate dense retriever based on availability and config."""
    if backend == "openai":
        return OpenAIDenseRetriever(schema, model_name=model_name or "text-embedding-3-small")
    elif backend == "sentence_transformers":
        return SentenceTransformerDenseRetriever(
            schema, model_name=model_name or "BAAI/bge-m3"
        )
    elif backend == "fast" or backend == "mock":
        return FastSemanticDenseRetriever(schema)
    
    # "auto" mode: check if sentence_transformers is already installed
    try:
        import sentence_transformers  # noqa: F401
        return SentenceTransformerDenseRetriever(
            schema, model_name=model_name or "BAAI/bge-m3"
        )
    except (ImportError, Exception):
        return FastSemanticDenseRetriever(schema)
