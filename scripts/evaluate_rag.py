"""Benchmark Hit@5 across retrieval ablations and Spoiler-Shield 0-leak verification."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from qdrant_client.models import FieldCondition, Filter, MatchAny

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.aliases import expand_aliases_deterministic
from src.config import settings
from src.ingest import tokenize_for_bm25
from src.retriever import PensieveRetriever, compute_allowed_books, reciprocal_rank_fusion


def _load_child_texts(retriever: PensieveRetriever) -> dict[str, dict[str, Any]]:
    """Build a quick child_id/parent_id text lookup by reading parent texts & child search metadata."""
    # Note: for child-level reranking ablation without storing 23k child strings separately,
    # we can read child texts directly from the PDFs? No, Qdrant payload didn't store raw child text,
    # only parent_id! So we can use parent text for parent-doc toggle vs child-position snippet,
    # OR let's check: Qdrant payload has parent_id, book_id, section_num, page_start, page_end!
    return {}


def eval_dense_only(
    retriever: PensieveRetriever,
    query: str,
    allowed_books: list[int],
    top_k: int = 5,
    limit: int = 35,
) -> list[tuple[int, int, str]]:
    """Return top_k unique (book_id, section_num, parent_id) via dense Qdrant search only."""
    q_vec = retriever._encode_query(query)
    q_filter = Filter(must=[FieldCondition(key="book_id", match=MatchAny(any=allowed_books))])
    hits = retriever._qdrant.query_points(
        collection_name=retriever.cfg.qdrant_collection,
        query=q_vec,
        query_filter=q_filter,
        limit=limit,
        with_payload=True,
    ).points
    out: list[tuple[int, int, str]] = []
    seen: set[str] = set()
    for pt in hits:
        pid = pt.payload["parent_id"]
        if pid not in seen:
            seen.add(pid)
            out.append((int(pt.payload["book_id"]), int(pt.payload["section_num"]), pid))
            if len(out) >= top_k:
                break
    return out


def eval_bm25_only(
    retriever: PensieveRetriever,
    query: str,
    allowed_books: list[int],
    top_k: int = 5,
    limit: int = 35,
) -> list[tuple[int, int, str]]:
    """Return top_k unique (book_id, section_num, parent_id) via BM25 lexical search only."""
    tokens = tokenize_for_bm25(query)
    if not tokens:
        return []
    scores = np.asarray(retriever._bm25.get_scores(tokens), dtype=np.float32)
    mask = np.zeros(len(scores), dtype=bool)
    for b_id in allowed_books:
        if b_id in retriever._bm25_book_masks:
            mask |= retriever._bm25_book_masks[b_id]
    masked = np.where(mask, scores, -1.0)
    top_n = min(limit, int(np.sum(mask)))
    if top_n <= 0:
        return []
    top_idx = np.argpartition(masked, -top_n)[-top_n:]
    top_idx = top_idx[np.argsort(masked[top_idx])[::-1]]

    # Fetch section_num from parents for accurate scoring
    cand_pids: list[str] = []
    seen: set[str] = set()
    for idx in top_idx:
        if masked[idx] <= 0:
            continue
        pid = retriever._bm25_meta[int(idx)]["parent_id"]
        if pid not in seen:
            seen.add(pid)
            cand_pids.append(pid)
            if len(cand_pids) >= top_k:
                break
    pmap = retriever._fetch_parents(cand_pids)
    return [(pmap[pid].book_id, pmap[pid].section_num, pid) for pid in cand_pids if pid in pmap]


def eval_hybrid_rrf(
    retriever: PensieveRetriever,
    query: str,
    allowed_books: list[int],
    top_k: int = 5,
) -> list[tuple[int, int, str]]:
    """Hybrid Dense + BM25 + Alias Expansion fused via RRF (no CrossEncoder reranker)."""
    aliases = expand_aliases_deterministic(query)
    lex_q = query if not aliases else f"{query} {' '.join(aliases[:8])}"
    dense_q = query if not aliases else f"{query} ({', '.join(aliases[:4])})"

    dense_cands = eval_dense_only(retriever, dense_q, allowed_books, top_k=35, limit=35)
    lex_cands = eval_bm25_only(retriever, lex_q, allowed_books, top_k=35, limit=35)
    fused = reciprocal_rank_fusion(
        [p[2] for p in dense_cands],
        [p[2] for p in lex_cands],
    )[:top_k]
    pids = [pid for pid, _ in fused]
    pmap = retriever._fetch_parents(pids)
    return [(pmap[pid].book_id, pmap[pid].section_num, pid) for pid in pids if pid in pmap]


def eval_hybrid_parent_rerank(
    retriever: PensieveRetriever,
    query: str,
    allowed_books: list[int],
    top_k: int = 5,
) -> list[tuple[int, int, str]]:
    """Full stack: Hybrid RRF + Alias Expansion + Parent-Document expansion + CrossEncoder Reranker."""
    passages = retriever.retrieve(
        query=query,
        expanded_terms=None,
        mode="oracle",
        max_book=max(b for b in allowed_books if b <= 7),
        include_cursed_child=(8 in allowed_books),
        top_k=top_k,
    )
    return [(p.book_id, p.section_num, p.parent_id) for p in passages]


def score_hits(preds: list[tuple[int, int, str]], targets: list[list[int]]) -> tuple[bool, float]:
    target_set = {(int(b), int(c)) for b, c in targets}
    for rank, (b, c, _pid) in enumerate(preds[:5], start=1):
        if (b, c) in target_set:
            return True, 1.0 / rank
    return False, 0.0


def main() -> None:
    dataset = json.loads((BASE_DIR / "tests" / "eval_dataset.json").read_text(encoding="utf-8"))
    questions = dataset["retrieval_questions"]
    spoiler_tests = dataset["spoiler_tests"]

    retriever = PensieveRetriever(settings)
    retriever.ensure_loaded()
    allowed_all = compute_allowed_books(max_book=7, include_cursed_child=True)

    configs = [
        ("Dense Only", eval_dense_only),
        ("BM25 Only", eval_bm25_only),
        ("Hybrid (RRF)", eval_hybrid_rrf),
        ("Hybrid + Parent-Doc + Reranker", eval_hybrid_parent_rerank),
    ]

    summary_rows: list[dict[str, Any]] = []
    per_question_failures: dict[str, list[str]] = {}

    for cfg_name, fn in configs:
        t0 = time.time()
        hits = 0
        mrr_sum = 0.0
        cat_counts: dict[str, list[int]] = {}
        misses: list[str] = []

        for q in questions:
            preds = fn(retriever, q["question"], allowed_all, top_k=5)
            is_hit, rr = score_hits(preds, q["expected_targets"])
            hits += int(is_hit)
            mrr_sum += rr
            cat = q["category"]
            cat_counts.setdefault(cat, [0, 0])
            cat_counts[cat][1] += 1
            if is_hit:
                cat_counts[cat][0] += 1
            else:
                misses.append(f"{q['id']}: {q['question']} (got {[(b, c) for b, c, _ in preds]})")

        elapsed = round(time.time() - t0, 2)
        n = len(questions)
        row = {
            "config": cfg_name,
            "hits": hits,
            "total": n,
            "hit_rate_at_5": round(100.0 * hits / n, 1),
            "mrr_at_5": round(mrr_sum / n, 3),
            "elapsed_s": elapsed,
            "categories": {
                k: {
                    "hits": v[0],
                    "total": v[1],
                    "pct": round(100.0 * v[0] / v[1], 1),
                }
                for k, v in cat_counts.items()
            },
        }
        summary_rows.append(row)
        per_question_failures[cfg_name] = misses
        print(
            f"[{cfg_name}] Hit@5: {hits}/{n} ({row['hit_rate_at_5']}%) | "
            f"MRR@5: {row['mrr_at_5']} | {elapsed}s"
        )

    # Spoiler-Leak Evaluation (15 later-book questions with earlier reading bounds)
    spoiler_leaks = 0
    spoiler_details: list[dict[str, Any]] = []
    for sp in spoiler_tests:
        passages = retriever.retrieve(
            query=sp["query"],
            mode="oracle",
            max_book=sp["max_book"],
            include_cursed_child=sp["include_cursed_child"],
            top_k=5,
        )
        leaked_books = [
            p.book_id for p in passages
            if p.book_id > sp["max_book"] or (not sp["include_cursed_child"] and p.book_id == 8)
        ]
        if leaked_books:
            spoiler_leaks += 1
        spoiler_details.append({
            "id": sp["id"],
            "max_book": sp["max_book"],
            "answer_book": sp["answer_book"],
            "returned_books": [p.book_id for p in passages],
            "leaked": bool(leaked_books),
        })

    print(f"\n[Spoiler-Leak Test] Leaks: {spoiler_leaks}/{len(spoiler_tests)}")

    out = {
        "total_questions": len(questions),
        "configs": summary_rows,
        "misses": per_question_failures,
        "spoiler_test": {
            "total": len(spoiler_tests),
            "leaks": spoiler_leaks,
            "details": spoiler_details,
        },
    }
    out_path = settings.data_dir / "eval_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved detailed results to {out_path}")


if __name__ == "__main__":
    main()
