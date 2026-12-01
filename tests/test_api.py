"""End-to-end integration tests for FastAPI + LangGraph + Groq + Hybrid Index."""

from fastapi.testclient import TestClient

from src.app import app


def test_health_and_books():
    with TestClient(app) as client:
        r = client.get("/api/health")
        assert r.status_code == 200
        h = r.json()
        assert h["index_ready"] is True
        assert h["groq_configured"] is True
        assert h["total_parents"] > 4000

        b = client.get("/api/books")
        assert b.status_code == 200
        books = b.json()["books"]
        assert len(books) == 8
        assert [bk["short_code"] for bk in books] == ["HP1", "HP2", "HP3", "HP4", "HP5", "HP6", "HP7", "CC"]


def test_oracle_and_spoiler_shield():
    with TestClient(app) as client:
        # Full canon: Half-Blood Prince is Severus Snape
        r_full = client.post("/api/ask", json={
            "query": "Who is the Half-Blood Prince?",
            "mode": "oracle",
            "max_book": 7,
            "include_cursed_child": False,
        })
        assert r_full.status_code == 200
        d_full = r_full.json()
        assert "snape" in d_full["answer"].lower()
        assert len(d_full["citations"]) >= 1
        assert all(c["book_id"] <= 7 for c in d_full["citations"])

        # Spoiler Shield at Book 4: must NOT leak Book 6 passages
        r_shield = client.post("/api/ask", json={
            "query": "Who is the Half-Blood Prince?",
            "mode": "oracle",
            "max_book": 4,
            "include_cursed_child": False,
        })
        assert r_shield.status_code == 200
        d_shield = r_shield.json()
        assert all(c["book_id"] <= 4 for c in d_shield["citations"])


def test_timeline_quote_factcheck_and_cursed_child():
    with TestClient(app) as client:
        # Timeline Tracer
        r_tl = client.post("/api/ask", json={
            "query": "Trace appearances of the Vanishing Cabinet across the series",
            "mode": "timeline",
            "max_book": 7,
            "include_cursed_child": False,
        })
        assert r_tl.status_code == 200
        d_tl = r_tl.json()
        book_ids = [c["book_id"] for c in d_tl["citations"]]
        assert book_ids == sorted(book_ids)
        assert len(set(book_ids)) >= 2

        # Accio Quote
        r_q = client.post("/api/ask", json={
            "query": "Find the exact quote where Dumbledore asks Harry if he put his name in the Goblet of Fire",
            "mode": "quote",
            "max_book": 7,
            "include_cursed_child": False,
        })
        assert r_q.status_code == 200
        d_q = r_q.json()
        assert "calmly" in d_q["answer"].lower() or "goblet of fire" in d_q["answer"].lower()

        # Marauder's Fact-Check
        r_fc = client.post("/api/ask", json={
            "query": "Dumbledore screamed furiously while grabbing Harry when asking if he put his name in the Goblet of Fire.",
            "mode": "fact_check",
            "max_book": 7,
            "include_cursed_child": False,
        })
        assert r_fc.status_code == 200
        d_fc = r_fc.json()
        assert d_fc["verdict"] in {"Contradicted / Movie Myth", "Unverified in Books", "Confirmed Canon", "Cursed Child Only"}
        assert "myth" in d_fc["verdict"].lower() or "contradicted" in d_fc["verdict"].lower()

        # Cursed Child + Passage lookup
        r_cc = client.post("/api/ask", json={
            "query": "Who is Delphi in Cursed Child?",
            "mode": "oracle",
            "max_book": 7,
            "include_cursed_child": True,
        })
        assert r_cc.status_code == 200
        d_cc = r_cc.json()
        assert len(d_cc["citations"]) >= 1
        pid = d_cc["citations"][0]["parent_id"]
        r_p = client.get(f"/api/passage/{pid}")
        assert r_p.status_code == 200
        assert r_p.json()["parent_id"] == pid
