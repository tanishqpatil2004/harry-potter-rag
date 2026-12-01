# The Pensieve — Harry Potter Canon RAG

A Harry Potter fanbase-focused RAG built with **LangChain**, **LangGraph**, **Groq API**, **Qdrant (local)**, **BM25**, **BGE embeddings & CrossEncoder reranker**, and **FastAPI**.

## Indexed Corpus (Canonical Books Only)
- **Books 1–7 (`core_novel`)**: *Sorcerer's Stone* through *Deathly Hallows* (chapter-aware parsing via PDF TOC + printed page tracking)
- **Play Script (`cursed_child`)**: *Harry Potter and the Cursed Child* (Act/Scene/Speaker-aware parsing)
- Companion books, prequels, and web stubs are strictly excluded.

## Key Features
- **Hybrid Parent-Child Retrieval**: Small-to-big chunking (`23,397` child chunks in Qdrant + BM25 fused with Reciprocal Rank Fusion, expanded to `7,779` full parent passages in SQLite, reranked with `BAAI/bge-reranker-base` on CUDA).
- **Groq Dual-Model CRAG Pipeline**:
  - Fast router & relevance grader (`openai/gpt-oss-20b`) with Wizarding World alias expansion (*Padfoot / Sirius Black / Snuffles*, *Half-Blood Prince / Severus Snape*, etc.) and 1-hop corrective query rewrite.
  - Flagship synthesis (`openai/gpt-oss-120b`, with `qwen/qwen3.8-27b` rate-limit fallback) with strict inline `[N]` citations.
- **Spoiler Shield**: Hard metadata filter (`book_id <= max_book`) for Books 1–7.
- **Canon Tier Toggle**: Include or exclude *Cursed Child*.
- **4 Fanbase Modes**:
  1. **Exact Canon Oracle** — grounded answers with clickable `[N]` citations
  2. **Timeline Tracer** — stratified per-book retrieval sorted chronologically
  3. **Accio Quote** — exact verbatim quotes with Book, Chapter/Scene, and Page
  4. **Marauder's Fact-Check** — evaluates fan theories and movie myths with verdict badges

## Evaluation Results

Evaluated across **36 ground-truth questions** ([`tests/eval_dataset.json`](tests/eval_dataset.json)) spanning facts (`12`), Wizarding World aliases (`9`), spells/items (`9`), and multi-book questions (`6`), plus **15 spoiler-leak probes** where answers exist only in later books:

| Configuration | Overall Hit@5 | MRR@5 | Facts (12) | Aliases (9) | Spells/Items (9) | Multi-Book (6) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BM25 Only** | 27/36 (**75.0%**) | 0.503 | 83.3% | 55.6% | 100.0% | 50.0% |
| **Hybrid (RRF)** | 32/36 (**88.9%**) | 0.725 | 91.7% | 77.8% | 100.0% | 83.3% |
| **Dense Only (`bge-base-en-v1.5`)** | 33/36 (**91.7%**) | 0.781 | 100.0% | 66.7% | 100.0% | 100.0% |
| **Hybrid + Parent-Doc + Reranker (`bge-reranker-base`)** | **35/36 (97.2%)** | 0.777 | **100.0%** | **88.9%** | **100.0%** | **100.0%** |

- **Dense-Only → Hybrid + Parent-Doc + Reranker**: **+5.5 pp overall Hit@5 jump** (`91.7%` → `97.2%`), driven by **+22.2 pp** on alias-heavy queries (`66.7%` → `88.9%`).
- **Spoiler-Leak Test**: **0 / 15 leaks (100% spoiler-safe)** — across 15 queries targeting later-book or *Cursed Child* revelations with earlier `max_book` bounds, zero out-of-scope passages were retrieved.

## Commands

Run the server:
```powershell
d:\WIZARD RAG\.venv\Scripts\python.exe -m uvicorn src.app:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000`.

Rebuild the index:
```powershell
d:\WIZARD RAG\.venv\Scripts\python.exe scripts/build_index.py
```

Run retrieval & spoiler-leak benchmark:
```powershell
d:\WIZARD RAG\.venv\Scripts\python.exe scripts/evaluate_rag.py
```

Run tests (stop the server first because local Qdrant holds a file lock):
```powershell
d:\WIZARD RAG\.venv\Scripts\python.exe -m pytest -v
```
