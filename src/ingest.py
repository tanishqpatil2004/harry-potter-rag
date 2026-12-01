"""Chapter-aware and script-aware PDF ingestion for The Pensieve RAG."""

from __future__ import annotations

import json
import pickle
import re
import shutil
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src.config import BOOK_CATALOG, BookSpec, Settings, settings


_TOC_CHAPTER_RE = re.compile(r"^(?P<title>.+?)\s*·\s*(?P<page>\d+)\s*$")
_RUNNING_PAGE_RE = re.compile(r"^\s*[\x91‘’']?\s*(?:\d+|[ivxlcdm]+)\s*[\x91‘’']?\s*$", re.IGNORECASE)
_ACT_SCENE_RE = re.compile(
    r"^(ACT\s+(?:ONE|TWO|THREE|FOUR))\s*,\s*(SCENE\s+(?:[A-Z]+|\d+))\s*$",
    re.IGNORECASE,
)
_TOKEN_RE = re.compile(r"[a-z0-9']+")


@dataclass
class SectionSpan:
    book: BookSpec
    section_num: int
    section_title: str
    act: str
    scene: str
    pages: list[tuple[int, str]]  # [(printed_page_num, cleaned_text), ...]


def tokenize_for_bm25(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer preserving apostrophes for spells and names."""
    return _TOKEN_RE.findall(text.lower())


def discover_target_pdfs(pdf_dir: str | Path) -> list[tuple[BookSpec, Path]]:
    """Locate the exact 8 canonical PDFs (HP 1-7 + Cursed Child) inside pdf_dir."""
    root = Path(pdf_dir)
    if not root.exists():
        raise FileNotFoundError(f"PDF directory does not exist: {root}")

    all_pdfs = [p for p in root.rglob("*.pdf") if p.is_file()]
    resolved: list[tuple[BookSpec, Path]] = []
    for spec in BOOK_CATALOG:
        matches = [
            p for p in all_pdfs
            if spec.match_substring.lower() in p.name.lower()
            and "hp 0" not in p.name.lower()
        ]
        if not matches:
            raise FileNotFoundError(
                f"Could not find PDF for {spec.title} (expected substring '{spec.match_substring}') in {root}"
            )
        resolved.append((spec, matches[0]))
    return resolved


def clean_page_text(raw_text: str, running_header: str = "") -> str:
    """Clean running headers, page numbers, and soft line-break hyphenations."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    lines = text.splitlines()
    cleaned_lines: list[str] = []

    header_norm = re.sub(r"\s+", " ", running_header).strip().lower()
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            cleaned_lines.append("")
            continue
        if _RUNNING_PAGE_RE.match(stripped):
            continue
        if "thegeniusandherquirks" in stripped.lower():
            continue
        # Strip repeated uppercase running chapter title near the top of pages
        if idx <= 3 and header_norm:
            cand_norm = re.sub(r"\s+", " ", stripped).strip().lower()
            if cand_norm == header_norm and stripped.isupper():
                continue
        cleaned_lines.append(line.rstrip())

    joined = "\n".join(cleaned_lines)
    # Rejoin soft hyphenated line-breaks (e.g. "unwel-\ncome" -> "unwelcome")
    joined = re.sub(r"([A-Za-z])-\s*\n\s*([a-z])", r"\1\2", joined)
    # Collapse excessive blank lines
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def _find_toc_end_pdf_page(toc: list[list[Any]], total_pages: int) -> int:
    for level, title, page in toc:
        clean_t = title.strip().lower()
        if clean_t in {"credits", "about the production", "copyright"} and page > 20:
            return page - 1  # 0-based exclusive bound
    return total_pages


def parse_novel_chapters(doc: pymupdf.Document, book: BookSpec) -> list[SectionSpan]:
    """Extract clean chapter sections for HP 1-7 using the embedded PDF TOC."""
    toc = doc.get_toc()
    chapters: list[tuple[int, str, int, int]] = []  # (num, title, start_pdf_idx, start_book_page)

    for _level, raw_title, pdf_page in toc:
        title_str = raw_title.replace("\r", "").strip()
        m = _TOC_CHAPTER_RE.match(title_str)
        if m:
            chapters.append((
                len(chapters) + 1,
                m.group("title").strip(),
                max(0, int(pdf_page) - 1),
                int(m.group("page")),
            ))

    if not chapters:
        raise ValueError(f"No TOC chapters detected in {book.title}")

    end_pdf_idx = _find_toc_end_pdf_page(toc, len(doc))
    spans: list[SectionSpan] = []

    for i, (ch_num, ch_title, start_idx, start_book_page) in enumerate(chapters):
        next_idx = chapters[i + 1][2] if i + 1 < len(chapters) else end_pdf_idx
        pages: list[tuple[int, str]] = []
        for p_idx in range(start_idx, min(next_idx, len(doc))):
            raw = doc[p_idx].get_text("text")
            cleaned = clean_page_text(raw, running_header=ch_title)
            if cleaned:
                book_page = start_book_page + (p_idx - start_idx)
                pages.append((book_page, cleaned))
        if pages:
            spans.append(
                SectionSpan(
                    book=book,
                    section_num=ch_num,
                    section_title=ch_title,
                    act="",
                    scene="",
                    pages=pages,
                )
            )
    return spans


def parse_cursed_child_scenes(doc: pymupdf.Document, book: BookSpec) -> list[SectionSpan]:
    """Extract Act/Scene sections from Harry Potter and the Cursed Child play script."""
    toc = doc.get_toc()
    start_idx = 11
    for _level, raw_title, pdf_page in toc:
        if "act one" in raw_title.strip().lower():
            start_idx = max(0, int(pdf_page) - 1)
            break
    end_idx = _find_toc_end_pdf_page(toc, len(doc))

    spans: list[SectionSpan] = []
    cur_act = "ACT ONE"
    cur_scene = "SCENE ONE"
    cur_setting = ""
    cur_pages: list[tuple[int, str]] = []
    scene_counter = 0

    def flush_scene() -> None:
        nonlocal cur_pages, scene_counter
        if cur_pages:
            scene_counter += 1
            title = f"{cur_act}, {cur_scene}" + (f" — {cur_setting}" if cur_setting else "")
            spans.append(
                SectionSpan(
                    book=book,
                    section_num=scene_counter,
                    section_title=title,
                    act=cur_act,
                    scene=cur_scene,
                    pages=cur_pages,
                )
            )
            cur_pages = []

    for p_idx in range(start_idx, min(end_idx, len(doc))):
        raw = doc[p_idx].get_text("text")
        cleaned = clean_page_text(raw)
        if not cleaned:
            continue
        lines = [ln.strip() for ln in cleaned.splitlines()]
        # Skip divider pages like "PART ONE" or "ACT ONE" alone
        non_empty = [ln for ln in lines if ln]
        if len(non_empty) <= 2 and all(
            re.match(r"^(PART|ACT)\s+(ONE|TWO|THREE|FOUR)$", ln, re.IGNORECASE) for ln in non_empty
        ):
            continue

        m = _ACT_SCENE_RE.match(non_empty[0]) if non_empty else None
        if m:
            flush_scene()
            cur_act = m.group(1).upper()
            cur_scene = m.group(2).upper()
            cur_setting = non_empty[1].title() if len(non_empty) > 1 and non_empty[1].isupper() else ""

        cur_pages.append((p_idx + 1, cleaned))

    flush_scene()
    return spans


def _build_section_chunks(span: SectionSpan) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Create Parent Passages and Child Chunks for one Chapter/Scene preserving page numbers."""
    # Concatenate pages while remembering char span -> printed page number
    full_parts: list[str] = []
    page_ranges: list[tuple[int, int, int]] = []  # (start_char, end_char, page_num)
    cursor = 0
    for page_num, text in span.pages:
        if full_parts:
            full_parts.append("\n\n")
            cursor += 2
        start = cursor
        full_parts.append(text)
        cursor += len(text)
        page_ranges.append((start, cursor, page_num))
    full_text = "".join(full_parts)

    separators = ["\n", ". ", " ", ""] if span.book.doc_format == "play_script" else ["\n\n", "\n", ". ", " ", ""]
    parent_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1400,
        chunk_overlap=220,
        separators=separators,
    )
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=420,
        chunk_overlap=80,
        separators=separators,
    )

    def resolve_pages(start_pos: int, end_pos: int) -> tuple[int, int]:
        matched = [p for s, e, p in page_ranges if e > start_pos and s < end_pos]
        if not matched:
            return span.pages[0][0], span.pages[-1][0]
        return min(matched), max(matched)

    parents: list[dict[str, Any]] = []
    children: list[dict[str, Any]] = []

    parent_texts = parent_splitter.split_text(full_text)
    search_from = 0
    for p_idx, p_text in enumerate(parent_texts):
        pos = full_text.find(p_text[:80], max(0, search_from - 260))
        if pos == -1:
            pos = search_from
        p_start = pos
        p_end = pos + len(p_text)
        search_from = max(search_from, p_end - 220)
        page_start, page_end = resolve_pages(p_start, p_end)

        parent_id = f"{span.book.short_code.lower()}_s{span.section_num:02d}_p{p_idx:03d}"
        parents.append({
            "parent_id": parent_id,
            "book_id": span.book.book_id,
            "short_code": span.book.short_code,
            "book_title": span.book.title,
            "canon_tier": span.book.canon_tier,
            "doc_format": span.book.doc_format,
            "section_num": span.section_num,
            "section_title": span.section_title,
            "act": span.act,
            "scene": span.scene,
            "page_start": page_start,
            "page_end": page_end,
            "text": p_text,
        })

        context_tag = (
            f"[{span.book.short_code} | {span.section_title}] "
            if span.book.doc_format == "play_script"
            else f"[{span.book.short_code} | Ch. {span.section_num}: {span.section_title}] "
        )
        for c_idx, c_text in enumerate(child_splitter.split_text(p_text)):
            child_id = f"{parent_id}_c{c_idx:02d}"
            search_text = f"{context_tag}{c_text}"
            children.append({
                "child_id": child_id,
                "parent_id": parent_id,
                "book_id": span.book.book_id,
                "short_code": span.book.short_code,
                "canon_tier": span.book.canon_tier,
                "section_num": span.section_num,
                "section_title": span.section_title,
                "page_start": page_start,
                "page_end": page_end,
                "search_text": search_text,
                "text": c_text,
            })

    return parents, children


def run_ingestion(cfg: Settings = settings, rebuild: bool = True) -> dict[str, Any]:
    """Ingest HP 1-7 + Cursed Child into SQLite parents, Qdrant vectors, and BM25 index."""
    t0 = time.time()
    cfg.data_dir.mkdir(parents=True, exist_ok=True)

    if rebuild:
        if cfg.qdrant_path.exists():
            shutil.rmtree(cfg.qdrant_path)
        if cfg.parents_db_path.exists():
            cfg.parents_db_path.unlink()
        if cfg.bm25_path.exists():
            cfg.bm25_path.unlink()

    targets = discover_target_pdfs(cfg.hp_pdf_dir)
    all_parents: list[dict[str, Any]] = []
    all_children: list[dict[str, Any]] = []
    book_stats: list[dict[str, Any]] = []

    for book, pdf_path in targets:
        doc = pymupdf.open(str(pdf_path))
        spans = (
            parse_cursed_child_scenes(doc, book)
            if book.doc_format == "play_script"
            else parse_novel_chapters(doc, book)
        )
        b_parents = 0
        b_children = 0
        for span in spans:
            p_list, c_list = _build_section_chunks(span)
            all_parents.extend(p_list)
            all_children.extend(c_list)
            b_parents += len(p_list)
            b_children += len(c_list)

        book_stats.append({
            "book_id": book.book_id,
            "short_code": book.short_code,
            "title": book.title,
            "canon_tier": book.canon_tier,
            "doc_format": book.doc_format,
            "pdf_pages": len(doc),
            "sections": len(spans),
            "parents": b_parents,
            "children": b_children,
            "source_file": pdf_path.name,
        })
        print(f"[Ingest] {book.short_code} ({book.title}): {len(spans)} sections, {b_parents} parents, {b_children} children")

    # 1. Persist Parent Passages to SQLite
    conn = sqlite3.connect(str(cfg.parents_db_path))
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS parents (
            parent_id TEXT PRIMARY KEY,
            book_id INTEGER NOT NULL,
            short_code TEXT NOT NULL,
            book_title TEXT NOT NULL,
            canon_tier TEXT NOT NULL,
            doc_format TEXT NOT NULL,
            section_num INTEGER NOT NULL,
            section_title TEXT NOT NULL,
            act TEXT NOT NULL,
            scene TEXT NOT NULL,
            page_start INTEGER NOT NULL,
            page_end INTEGER NOT NULL,
            text TEXT NOT NULL
        )
        """
    )
    conn.executemany(
        """
        INSERT OR REPLACE INTO parents
        (parent_id, book_id, short_code, book_title, canon_tier, doc_format,
         section_num, section_title, act, scene, page_start, page_end, text)
        VALUES (:parent_id, :book_id, :short_code, :book_title, :canon_tier, :doc_format,
                :section_num, :section_title, :act, :scene, :page_start, :page_end, :text)
        """,
        all_parents,
    )
    conn.commit()
    conn.close()

    # 2. Build BM25 index over child chunks
    tokenized_corpus = [tokenize_for_bm25(c["search_text"]) for c in all_children]
    bm25 = BM25Okapi(tokenized_corpus)
    bm25_meta = [
        {
            "child_id": c["child_id"],
            "parent_id": c["parent_id"],
            "book_id": c["book_id"],
            "canon_tier": c["canon_tier"],
        }
        for c in all_children
    ]
    with open(cfg.bm25_path, "wb") as f:
        pickle.dump({"bm25": bm25, "meta": bm25_meta}, f, protocol=pickle.HIGHEST_PROTOCOL)

    # 3. Embed child chunks on GPU/CPU and write to local Qdrant
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Embed] Loading {cfg.embedding_model} on {device}...")
    embedder = SentenceTransformer(cfg.embedding_model, device=device)
    dim = embedder.get_sentence_embedding_dimension()

    texts_to_embed = [c["search_text"] for c in all_children]
    vectors = embedder.encode(
        texts_to_embed,
        batch_size=128 if device == "cuda" else 32,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    client = QdrantClient(path=str(cfg.qdrant_path))
    client.create_collection(
        collection_name=cfg.qdrant_collection,
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )

    batch_size = 500
    for start in range(0, len(all_children), batch_size):
        end = min(start + batch_size, len(all_children))
        points = [
            PointStruct(
                id=idx,
                vector=vectors[idx].tolist(),
                payload={
                    "child_id": all_children[idx]["child_id"],
                    "parent_id": all_children[idx]["parent_id"],
                    "book_id": all_children[idx]["book_id"],
                    "short_code": all_children[idx]["short_code"],
                    "canon_tier": all_children[idx]["canon_tier"],
                    "section_num": all_children[idx]["section_num"],
                    "page_start": all_children[idx]["page_start"],
                    "page_end": all_children[idx]["page_end"],
                },
            )
            for idx in range(start, end)
        ]
        client.upsert(collection_name=cfg.qdrant_collection, points=points)
    client.close()

    elapsed = round(time.time() - t0, 2)
    manifest = {
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_seconds": elapsed,
        "embedding_model": cfg.embedding_model,
        "reranker_model": cfg.reranker_model,
        "total_parents": len(all_parents),
        "total_children": len(all_children),
        "books": book_stats,
    }
    cfg.manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[Ingest] Complete in {elapsed}s -> {len(all_parents)} parents, {len(all_children)} children.")
    return manifest
