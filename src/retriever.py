"""Hybrid Qdrant + BM25 + CrossEncoder + Parent-Passage Retriever for The Pensieve RAG."""

from __future__ import annotations

import pickle
import sqlite3
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchAny
from sentence_transformers import CrossEncoder, SentenceTransformer

from src.aliases import expand_aliases_deterministic
from src.config import Settings, settings
from src.ingest import tokenize_for_bm25


@dataclass
class RetrievedPassage:
    parent_id: str
    book_id: int
    short_code: str
    book_title: str
    canon_tier: str
    doc_format: str
    section_num: int
    section_title: str
    act: str
    scene: str
    page_start: int
    page_end: int
    text: str
    score: float = 0.0

    @property
    def citation_label(self) -> str:
        page_str = (
            f"p. {self.page_start}"
            if self.page_start == self.page_end
            else f"pp. {self.page_start}-{self.page_end}"
        )
        if self.doc_format == "play_script":
            return f"{self.short_code}, {self.section_title}, {page_str}"
        return f"{self.short_code}, Ch. {self.section_num} ({self.section_title}), {page_str}"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["citation_label"] = self.citation_label
        return data


def compute_allowed_books(max_book: int = 7, include_cursed_child: bool = True) -> list[int]:
    """Compute allowed book IDs respecting the Spoiler Shield and Canon Tier toggles."""
    bounded_max = max(1, min(7, int(max_book)))
    books = list(range(1, bounded_max + 1))
    if include_cursed_child:
        books.append(8)
    return books


def reciprocal_rank_fusion(
    dense_ranks: list[str],
    lexical_ranks: list[str],
    k: int = 60,
    dense_weight: float = 1.0,
    lexical_weight: float = 1.0,
) -> list[tuple[str, float]]:
    """Fuse dense and BM25 parent_id ranked lists via weighted Reciprocal Rank Fusion."""
    scores: dict[str, float] = {}
    for rank, pid in enumerate(dense_ranks, start=1):
        scores[pid] = scores.get(pid, 0.0) + dense_weight / (k + rank)
    for rank, pid in enumerate(lexical_ranks, start=1):
        scores[pid] = scores.get(pid, 0.0) + lexical_weight / (k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


class PensieveRetriever:
    """Lazy-initialized hybrid retriever backed by Qdrant, BM25, SQLite, and CrossEncoder."""

    def __init__(self, cfg: Settings = settings) -> None:
        self.cfg = cfg
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._embedder: SentenceTransformer | None = None
        self._reranker: CrossEncoder | None = None
        self._qdrant: QdrantClient | None = None
        self._bm25 = None
        self._bm25_meta: list[dict[str, Any]] = []
        self._bm25_book_masks: dict[int, np.ndarray] = {}

    def ensure_loaded(self) -> None:
        if not self.cfg.qdrant_path.exists() or not self.cfg.parents_db_path.exists():
            raise RuntimeError(
                "Vector index not built yet. Run `python scripts/build_index.py` first."
            )
        if self._embedder is None:
            self._embedder = SentenceTransformer(self.cfg.embedding_model, device=self.device)
        if self._reranker is None:
            try:
                self._reranker = CrossEncoder(self.cfg.reranker_model, device=self.device)
            except Exception as exc:
                print(f"[Retriever] Warning: CrossEncoder unavailable ({exc}); falling back to RRF scores.")
                self._reranker = None
        if self._qdrant is None:
            self._qdrant = QdrantClient(path=str(self.cfg.qdrant_path))
        if self._bm25 is None:
            with open(self.cfg.bm25_path, "rb") as f:
                payload = pickle.load(f)
            self._bm25 = payload["bm25"]
            self._bm25_meta = payload["meta"]
            book_ids = np.array([m["book_id"] for m in self._bm25_meta], dtype=np.int32)
            for b_id in range(1, 9):
                self._bm25_book_masks[b_id] = (book_ids == b_id)

    def _encode_query(self, query: str) -> list[float]:
        assert self._embedder is not None
        text = query
        if "bge" in self.cfg.embedding_model.lower():
            text = f"Represent this sentence for searching relevant passages: {query}"
        vec = self._embedder.encode([text], normalize_embeddings=True)[0]
        return vec.tolist()

    def _fetch_parents(self, parent_ids: list[str]) -> dict[str, RetrievedPassage]:
        if not parent_ids:
            return {}
        conn = sqlite3.connect(str(self.cfg.parents_db_path))
        conn.row_factory = sqlite3.Row
        placeholders = ",".join("?" for _ in parent_ids)
        rows = conn.execute(
            f"SELECT * FROM parents WHERE parent_id IN ({placeholders})",
            parent_ids,
        ).fetchall()
        conn.close()
        result: dict[str, RetrievedPassage] = {}
        for row in rows:
            result[row["parent_id"]] = RetrievedPassage(
                parent_id=row["parent_id"],
                book_id=row["book_id"],
                short_code=row["short_code"],
                book_title=row["book_title"],
                canon_tier=row["canon_tier"],
                doc_format=row["doc_format"],
                section_num=row["section_num"],
                section_title=row["section_title"],
                act=row["act"],
                scene=row["scene"],
                page_start=row["page_start"],
                page_end=row["page_end"],
                text=row["text"],
            )
        return result

    def get_passage(self, parent_id: str) -> RetrievedPassage | None:
        if not self.cfg.parents_db_path.exists():
            return None
        return self._fetch_parents([parent_id]).get(parent_id)

    def _hybrid_candidates(
        self,
        dense_query: str,
        lexical_query: str,
        allowed_books: list[int],
        child_limit: int = 35,
        parent_limit: int = 18,
    ) -> list[tuple[RetrievedPassage, float]]:
        self.ensure_loaded()
        assert self._qdrant is not None and self._bm25 is not None

        # 1. Dense Qdrant search with native book_id filter
        q_vec = self._encode_query(dense_query)
        q_filter = Filter(
            must=[FieldCondition(key="book_id", match=MatchAny(any=allowed_books))]
        )
        dense_hits = self._qdrant.query_points(
            collection_name=self.cfg.qdrant_collection,
            query=q_vec,
            query_filter=q_filter,
            limit=child_limit,
            with_payload=True,
        ).points

        dense_parents: list[str] = []
        seen_dense: set[str] = set()
        for pt in dense_hits:
            pid = pt.payload["parent_id"]
            if pid not in seen_dense:
                seen_dense.add(pid)
                dense_parents.append(pid)

        # 2. BM25 lexical search masked to allowed_books
        tokens = tokenize_for_bm25(lexical_query)
        lexical_parents: list[str] = []
        if tokens:
            scores = np.asarray(self._bm25.get_scores(tokens), dtype=np.float32)
            mask = np.zeros(len(scores), dtype=bool)
            for b_id in allowed_books:
                if b_id in self._bm25_book_masks:
                    mask |= self._bm25_book_masks[b_id]
            masked_scores = np.where(mask, scores, -1.0)
            top_n = min(child_limit, int(np.sum(mask)))
            if top_n > 0:
                top_idx = np.argpartition(masked_scores, -top_n)[-top_n:]
                top_idx = top_idx[np.argsort(masked_scores[top_idx])[::-1]]
                seen_lex: set[str] = set()
                for idx in top_idx:
                    if masked_scores[idx] <= 0:
                        continue
                    pid = self._bm25_meta[int(idx)]["parent_id"]
                    if pid not in seen_lex:
                        seen_lex.add(pid)
                        lexical_parents.append(pid)

        fused = reciprocal_rank_fusion(dense_parents, lexical_parents)[:parent_limit]
        parent_ids = [pid for pid, _ in fused]
        parent_map = self._fetch_parents(parent_ids)
        return [(parent_map[pid], rrf_score) for pid, rrf_score in fused if pid in parent_map]

    def _rerank(
        self,
        query: str,
        candidates: list[tuple[RetrievedPassage, float]],
        top_k: int,
    ) -> list[RetrievedPassage]:
        if not candidates:
            return []
        passages = [p for p, _ in candidates]
        if self._reranker is not None:
            pairs = [(query, p.text) for p in passages]
            ce_scores = self._reranker.predict(pairs, show_progress_bar=False)
            for p, sc in zip(passages, ce_scores):
                p.score = float(sc)
            passages.sort(key=lambda item: item.score, reverse=True)
        else:
            for p, rrf in candidates:
                p.score = float(rrf)
        return passages[:top_k]

    def retrieve(
        self,
        query: str,
        expanded_terms: list[str] | None = None,
        mode: str = "oracle",
        max_book: int = 7,
        include_cursed_child: bool = True,
        target_books: list[int] | None = None,
        top_k: int = 7,
    ) -> list[RetrievedPassage]:
        """Retrieve and rerank parent passages respecting mode, spoiler shield, and canon tiers."""
        allowed = compute_allowed_books(max_book=max_book, include_cursed_child=include_cursed_child)
        if target_books:
            narrowed = [b for b in target_books if b in allowed]
            if narrowed:
                allowed = narrowed

        det_aliases = expand_aliases_deterministic(query)
        merged_terms: list[str] = []
        for term in [*(expanded_terms or []), *det_aliases]:
            if term and term.lower() not in query.lower() and term not in merged_terms:
                merged_terms.append(term)

        lexical_query = query if not merged_terms else f"{query} {' '.join(merged_terms[:8])}"
        dense_query = query if not merged_terms else f"{query} ({', '.join(merged_terms[:4])})"

        if mode == "timeline":
            return self._retrieve_timeline(
                query=query,
                dense_query=dense_query,
                lexical_query=lexical_query,
                allowed_books=allowed,
                per_book_k=2,
            )

        candidates = self._hybrid_candidates(
            dense_query=dense_query,
            lexical_query=lexical_query,
            allowed_books=allowed,
            child_limit=40 if mode == "quote" else 35,
            parent_limit=20,
        )
        return self._rerank(query=query, candidates=candidates, top_k=top_k)

    def _retrieve_timeline(
        self,
        query: str,
        dense_query: str,
        lexical_query: str,
        allowed_books: list[int],
        per_book_k: int = 2,
    ) -> list[RetrievedPassage]:
        """Stratified per-book retrieval sorted chronologically for multi-book arcs."""
        collected: list[RetrievedPassage] = []
        for b_id in sorted(allowed_books):
            cands = self._hybrid_candidates(
                dense_query=dense_query,
                lexical_query=lexical_query,
                allowed_books=[b_id],
                child_limit=15,
                parent_limit=6,
            )
            reranked = self._rerank(query=query, candidates=cands, top_k=per_book_k)
            for item in reranked:
                # Keep passages that are genuinely relevant (CrossEncoder logits > -4.0, or no reranker)
                if self._reranker is None or item.score > -4.0:
                    collected.append(item)

        # Fallback if strict threshold filtered everything
        if not collected:
            cands = self._hybrid_candidates(dense_query, lexical_query, allowed_books, child_limit=30, parent_limit=14)
            collected = self._rerank(query, cands, top_k=7)

        collected.sort(key=lambda p: (p.book_id, p.section_num, p.page_start))
        return collected
