#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.ingestion.indexer import ingest_documents  # noqa: E402


def main() -> None:
  parser = argparse.ArgumentParser(description="Ingest markdown documents into Chroma")
  parser.add_argument("--documents-path", default=None)
  parser.add_argument(
    "--chunking-mode",
    default=None,
    choices=["default", "handbook_subsections", "handbook_chapters_only"],
  )
  parser.add_argument("--no-reset", action="store_true")
  args = parser.parse_args()
  count = ingest_documents(
    documents_path=args.documents_path,
    chunking_mode=args.chunking_mode,
    reset=not args.no_reset,
  )
  print(f"Ingested {count} chunks")


if __name__ == "__main__":
  main()