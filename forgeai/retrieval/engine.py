"""Configurable hybrid retriever over ingested document chunks."""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from forgeai.ingestion.loader import DocumentChunk, chunk_sections, load_document_sections
from forgeai.schemas import RetrievalConfig, RetrievedChunk


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9][a-zA-Z0-9_./-]*", text.lower())


class BM25Index:
    """Lightweight Okapi BM25 implementation with zero external dependency."""

    def __init__(self, documents: List[List[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.documents = documents
        self.n_docs = len(documents)
        self.doc_freqs: Dict[str, int] = {}
        self.term_freqs: List[Counter] = []
        self.doc_lengths: List[int] = []

        for doc in documents:
            tf = Counter(doc)
            self.term_freqs.append(tf)
            self.doc_lengths.append(len(doc))
            for term in tf:
                self.doc_freqs[term] = self.doc_freqs.get(term, 0) + 1

        self.avg_dl = (sum(self.doc_lengths) / self.n_docs) if self.n_docs else 1.0
        self.idf: Dict[str, float] = {
            term: math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))
            for term, df in self.doc_freqs.items()
        }

    def score_all(self, query_tokens: List[str]) -> np.ndarray:
        if self.n_docs == 0:
            return np.array([], dtype=float)
        scores = np.zeros(self.n_docs, dtype=float)
        for q_tok in query_tokens:
            idf = self.idf.get(q_tok)
            if idf is None:
                continue
            for idx in range(self.n_docs):
                tf = self.term_freqs[idx].get(q_tok, 0)
                if tf == 0:
                    continue
                dl = self.doc_lengths[idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / max(self.avg_dl, 1e-6)))
                scores[idx] += idf * ((tf * (self.k1 + 1.0)) / max(denom, 1e-6))
        return scores


class HybridRetriever:
    """Builds and queries a hybrid BM25 + TF-IDF index for an agent's document folder."""

    def __init__(
        self,
        docs_dir: Path,
        config: Optional[RetrievalConfig] = None,
        embedding_backend: str = "tfidf",
        embedding_model: str = "all-MiniLM-L6-v2",
    ) -> None:
        self.docs_dir = Path(docs_dir)
        self.config = config or RetrievalConfig()
        self.embedding_backend = embedding_backend
        self.embedding_model = embedding_model
        self._sections = load_document_sections(self.docs_dir)
        self.chunks: List[DocumentChunk] = []
        self._bm25: Optional[BM25Index] = None
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._tfidf_matrix = None
        self._dense_model = None
        self._dense_embeddings: Optional[np.ndarray] = None
        self.rebuild_index(self.config)

    def rebuild_index(self, config: RetrievalConfig) -> None:
        self.config = config
        self.chunks = chunk_sections(
            self._sections,
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
        )
        texts = [c.text for c in self.chunks]
        tokenized = [_tokenize(t) for t in texts]
        self._bm25 = BM25Index(tokenized)

        if texts:
            self._vectorizer = TfidfVectorizer(
                ngram_range=(1, 2),
                stop_words="english",
                lowercase=True,
                sublinear_tf=True,
            )
            try:
                self._tfidf_matrix = self._vectorizer.fit_transform(texts)
            except ValueError:
                # Fallback if all tokens were stop words
                self._vectorizer = TfidfVectorizer(lowercase=True)
                self._tfidf_matrix = self._vectorizer.fit_transform(texts)
        else:
            self._vectorizer = None
            self._tfidf_matrix = None

        if self.embedding_backend == "sentence-transformers" and texts:
            try:
                from sentence_transformers import SentenceTransformer

                if self._dense_model is None:
                    self._dense_model = SentenceTransformer(self.embedding_model, local_files_only=True)
                self._dense_embeddings = np.asarray(
                    self._dense_model.encode(texts, normalize_embeddings=True)
                )
            except Exception:
                self._dense_embeddings = None

    def retrieve(self, query: str, *, top_k: Optional[int] = None) -> List[RetrievedChunk]:
        if not self.chunks or not query.strip():
            return []

        k = top_k or self.config.top_k
        mode = (self.config.search_mode or "hybrid").lower()
        threshold = self.config.similarity_threshold

        bm25_raw = self._bm25.score_all(_tokenize(query)) if self._bm25 else np.zeros(len(self.chunks))
        bm25_max = float(np.max(bm25_raw)) if bm25_raw.size and np.max(bm25_raw) > 0 else 1.0
        bm25_norm = bm25_raw / bm25_max

        if self._vectorizer is not None and self._tfidf_matrix is not None:
            q_vec = self._vectorizer.transform([query])
            tfidf_scores = cosine_similarity(q_vec, self._tfidf_matrix).flatten()
        else:
            tfidf_scores = np.zeros(len(self.chunks))

        dense_scores = np.zeros(len(self.chunks))
        if self._dense_embeddings is not None and self._dense_model is not None:
            q_emb = np.asarray(self._dense_model.encode([query], normalize_embeddings=True))[0]
            dense_scores = np.clip(self._dense_embeddings @ q_emb, 0.0, 1.0)

        if mode == "bm25":
            combined = bm25_norm
        elif mode == "tfidf":
            combined = tfidf_scores
        elif mode == "dense" and self._dense_embeddings is not None:
            combined = dense_scores
        else:
            # Hybrid fusion
            if self._dense_embeddings is not None:
                combined = 0.40 * bm25_norm + 0.25 * tfidf_scores + 0.35 * dense_scores
            else:
                combined = 0.55 * bm25_norm + 0.45 * tfidf_scores

        ranked_indices = np.argsort(combined)[::-1]
        results: List[RetrievedChunk] = []
        for idx in ranked_indices[: max(k * 2, k)]:
            score = float(combined[idx])
            if score < threshold:
                continue
            chunk = self.chunks[int(idx)]
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    source_document=chunk.source_document,
                    page_or_row=chunk.page_or_row,
                    text=chunk.text,
                    score=round(score, 4),
                )
            )
            if len(results) >= k:
                break
        return results

    def max_lexical_overlap(self, text: str) -> float:
        """Compute maximum token coverage of a statement against indexed chunks."""
        tokens = [t for t in _tokenize(text) if len(t) > 2]
        if not tokens or not self.chunks:
            return 0.0
        q_set = set(tokens)
        best = 0.0
        for ch in self.chunks:
            c_set = set(_tokenize(ch.text))
            overlap = len(q_set & c_set) / len(q_set)
            if overlap > best:
                best = overlap
        return round(best, 3)
