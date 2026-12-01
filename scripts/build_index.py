"""CLI script to build or rebuild The Pensieve hybrid index."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ingest import run_ingestion


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest HP 1-7 + Cursed Child into Qdrant + BM25 + SQLite.")
    parser.add_argument("--no-rebuild", action="store_true", help="Do not wipe existing data dir before ingesting.")
    args = parser.parse_args()
    run_ingestion(rebuild=not args.no_rebuild)


if __name__ == "__main__":
    main()
