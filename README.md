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
  - Flagship synthesis (`openai/gpt-oss-120b`) with strict inline `[N]` citations.
- **Spoiler Shield**: Hard metadata filter (`book_id <= max_book`) for Books 1–7.
- **Canon Tier Toggle**: Include or exclude *Cursed Child*.
- **4 Fanbase Modes**:
  1. **Exact Canon Oracle** — grounded answers with clickable `[N]` citations
  2. **Timeline Tracer** — stratified per-book retrieval sorted chronologically
  3. **Accio Quote** — exact verbatim quotes with Book, Chapter/Scene, and Page
  4. **Marauder's Fact-Check** — evaluates fan theories and movie myths with verdict badges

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

Run tests (stop the server first because local Qdrant holds a file lock):
```powershell
d:\WIZARD RAG\.venv\Scripts\python.exe -m pytest -v
```
