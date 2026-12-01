"""Unit tests for alias expansion, spoiler shield bounds, and RRF fusion."""

from src.aliases import expand_aliases_deterministic
from src.retriever import compute_allowed_books, reciprocal_rank_fusion


def test_compute_allowed_books_spoiler_shield():
    assert compute_allowed_books(max_book=3, include_cursed_child=False) == [1, 2, 3]
    assert compute_allowed_books(max_book=7, include_cursed_child=True) == [1, 2, 3, 4, 5, 6, 7, 8]
    assert compute_allowed_books(max_book=99, include_cursed_child=False) == [1, 2, 3, 4, 5, 6, 7]


def test_alias_expansion():
    terms = expand_aliases_deterministic("Where did Padfoot hide with the Half-Blood Prince?")
    assert "sirius black" in terms
    assert "severus snape" in terms


def test_reciprocal_rank_fusion_combines_signals():
    dense = ["p1", "p2", "p3"]
    lex = ["p2", "p4", "p1"]
    fused = reciprocal_rank_fusion(dense, lex)
    top_ids = [pid for pid, _ in fused]
    # p1 (rank 1 + 3) and p2 (rank 2 + 1) beat single-list items
    assert set(top_ids[:2]) == {"p1", "p2"}
