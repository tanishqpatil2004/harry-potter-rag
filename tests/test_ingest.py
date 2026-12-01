"""Unit tests for PDF discovery, cleaning, and chapter/scene parsing."""

from pathlib import Path
import pymupdf

from src.config import settings
from src.ingest import (
    clean_page_text,
    discover_target_pdfs,
    parse_cursed_child_scenes,
    parse_novel_chapters,
)


def test_discover_only_eight_canonical_books():
    resolved = discover_target_pdfs(settings.hp_pdf_dir)
    assert len(resolved) == 8
    ids = [spec.book_id for spec, _ in resolved]
    assert ids == [1, 2, 3, 4, 5, 6, 7, 8]
    names = [p.name.lower() for _, p in resolved]
    assert all("hp 0" not in n for n in names)
    assert all("beedle" not in n and "quidditch" not in n and "oceanofpdf" not in n for n in names)


def test_clean_page_text_strips_headers_and_fixes_hyphens():
    raw = "THE  BOY  WHO  LIVED\n\x91 9 \x91\nDumbledore seemed unwel-\ncome in the street.\n"
    cleaned = clean_page_text(raw, running_header="The Boy Who Lived")
    assert "THE  BOY  WHO  LIVED" not in cleaned
    assert "\x91" not in cleaned
    assert "unwelcome in the street." in cleaned


def test_parse_hp1_and_cursed_child():
    resolved = dict((spec.short_code, path) for spec, path in discover_target_pdfs(settings.hp_pdf_dir))
    hp1_spec = next(s for s, _ in discover_target_pdfs(settings.hp_pdf_dir) if s.short_code == "HP1")
    cc_spec = next(s for s, _ in discover_target_pdfs(settings.hp_pdf_dir) if s.short_code == "CC")

    hp1_doc = pymupdf.open(str(resolved["HP1"]))
    hp1_spans = parse_novel_chapters(hp1_doc, hp1_spec)
    assert len(hp1_spans) == 17
    assert hp1_spans[0].section_title == "The Boy Who Lived"
    assert hp1_spans[0].pages[0][0] == 1

    cc_doc = pymupdf.open(str(resolved["CC"]))
    cc_spans = parse_cursed_child_scenes(cc_doc, cc_spec)
    assert len(cc_spans) >= 30
    assert cc_spans[0].act == "ACT ONE"
    assert cc_spans[0].scene == "SCENE ONE"
