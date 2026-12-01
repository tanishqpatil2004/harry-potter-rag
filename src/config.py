"""Configuration and canonical book registry for The Pensieve RAG."""

from dataclasses import dataclass
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class BookSpec:
    book_id: int
    short_code: str
    title: str
    match_substring: str
    canon_tier: str  # "core_novel" | "cursed_child"
    doc_format: str  # "prose" | "play_script"
    year_label: str


BOOK_CATALOG: tuple[BookSpec, ...] = (
    BookSpec(1, "HP1", "Harry Potter and the Sorcerer's Stone", "HP 1 -", "core_novel", "prose", "Book 1"),
    BookSpec(2, "HP2", "Harry Potter and the Chamber of Secrets", "HP 2 -", "core_novel", "prose", "Book 2"),
    BookSpec(3, "HP3", "Harry Potter and the Prisoner of Azkaban", "HP 3 -", "core_novel", "prose", "Book 3"),
    BookSpec(4, "HP4", "Harry Potter and the Goblet of Fire", "HP 4 -", "core_novel", "prose", "Book 4"),
    BookSpec(5, "HP5", "Harry Potter and the Order of the Phoenix", "HP 5 -", "core_novel", "prose", "Book 5"),
    BookSpec(6, "HP6", "Harry Potter and the Half-Blood Prince", "HP 6 -", "core_novel", "prose", "Book 6"),
    BookSpec(7, "HP7", "Harry Potter and the Deathly Hallows", "HP 7 -", "core_novel", "prose", "Book 7"),
    BookSpec(8, "CC", "Harry Potter and the Cursed Child", "cursed_child", "cursed_child", "play_script", "Play (Cursed Child)"),
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    groq_api_key: str = ""
    hp_pdf_dir: str = (
        r"C:\Users\lenovo\Downloads\Harry Potter - Complete PDF Collection "
        r"[www.thegeniusandherquirks.wordpress.com]\Harry Potter - Complete PDF "
        r"Collection [www.thegeniusandherquirks.wordpress.com]"
    )
    embedding_model: str = "BAAI/bge-base-en-v1.5"
    reranker_model: str = "BAAI/bge-reranker-base"
    groq_fast_model: str = "openai/gpt-oss-20b"
    groq_main_model: str = "openai/gpt-oss-120b"

    data_dir: Path = BASE_DIR / "data"
    qdrant_collection: str = "hp_canon_chunks"

    @property
    def qdrant_path(self) -> Path:
        return self.data_dir / "qdrant_db"

    @property
    def parents_db_path(self) -> Path:
        return self.data_dir / "parents.sqlite"

    @property
    def bm25_path(self) -> Path:
        return self.data_dir / "bm25_index.pkl"

    @property
    def manifest_path(self) -> Path:
        return self.data_dir / "manifest.json"


settings = Settings()
