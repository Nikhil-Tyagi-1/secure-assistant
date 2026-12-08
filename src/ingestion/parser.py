from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class DocumentMeta:
  title: str
  doc_id: str
  team: str
  date: str
  version: str
  status: str
  source_file: str


def parse_markdown_document(path: Path) -> tuple[DocumentMeta, str]:
  text = path.read_text(encoding="utf-8")
  if not text.startswith("---"):
    raise ValueError(f"No front matter in {path}")
  parts = text.split("---", 2)
  if len(parts) < 3:
    raise ValueError(f"Invalid front matter in {path}")
  fm = yaml.safe_load(parts[1]) or {}
  body = parts[2].lstrip("\n")
  meta = DocumentMeta(
    title=str(fm.get("title", path.stem)),
    doc_id=str(fm.get("doc_id", path.stem)),
    team=str(fm.get("team", "all")),
    date=str(fm.get("date", "")),
    version=str(fm.get("version", "")),
    status=str(fm.get("status", "current")),
    source_file=path.name,
  )
  return meta, body