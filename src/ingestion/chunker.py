import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from src.ingestion.parser import parse_markdown_document

ChunkingMode = Literal["default", "handbook_subsections", "handbook_chapters_only"]


@dataclass
class Chunk:
  chunk_id: str
  text: str
  doc_id: str
  title: str
  team: str
  section_heading: str
  subsection_id: str
  section_path: str
  version: str
  date: str
  source_file: str
  chunk_level: str


def _is_current_status(status: str) -> bool:
  return status.strip().lower() == "current"


def _split_sections(body: str) -> list[tuple[str, str]]:
  """Split body into (h2 heading, content until next h2)."""
  pattern = re.compile(r"^## (.+)$", re.MULTILINE)
  matches = list(pattern.finditer(body))
  sections: list[tuple[str, str]] = []
  for i, m in enumerate(matches):
    heading = m.group(1).strip()
    start = m.end()
    end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
    content = body[start:end].strip()
    sections.append((heading, content))
  return sections


def _split_subsections(section_heading: str, section_content: str) -> list[tuple[str, str, str]]:
  pattern = re.compile(r"^### (.+)$", re.MULTILINE)
  matches = list(pattern.finditer(section_content))
  if not matches:
    return []
  subs: list[tuple[str, str, str]] = []
  for i, m in enumerate(matches):
    sub_heading = m.group(1).strip()
    start = m.end()
    end = matches[i + 1].start() if i + 1 < len(matches) else len(section_content)
    sub_content = section_content[start:end].strip()
    sub_id_match = re.match(r"^(\d+(?:\.\d+)*)", sub_heading)
    sub_id = sub_id_match.group(1) if sub_id_match else sub_heading.split()[0]
    section_path = f"{section_heading} > {sub_heading}"
    full_text = f"### {sub_heading}\n\n{sub_content}"
    subs.append((sub_id, section_path, full_text))
  return subs


def chunk_document(path: Path, mode: ChunkingMode = "handbook_subsections") -> list[Chunk]:
  meta, body = parse_markdown_document(path)
  if not _is_current_status(meta.status):
    return []

  is_handbook = meta.doc_id == "all-employee-handbook"
  chunks: list[Chunk] = []
  sections = _split_sections(body)

  for heading, content in sections:
    h2_text = f"## {heading}\n\n{content}".strip()
    h2_id = f"{meta.doc_id}::{heading}"

    if not is_handbook or mode == "handbook_chapters_only" or mode == "default":
      chunks.append(
        Chunk(
          chunk_id=f"{h2_id}::h2",
          text=h2_text,
          doc_id=meta.doc_id,
          title=meta.title,
          team=meta.team,
          section_heading=heading,
          subsection_id="",
          section_path=heading,
          version=meta.version,
          date=meta.date,
          source_file=meta.source_file,
          chunk_level="h2",
        )
      )

    if is_handbook and mode == "handbook_subsections":
      subs = _split_subsections(heading, content)
      for sub_id, section_path, sub_text in subs:
        chunks.append(
          Chunk(
            chunk_id=f"{meta.doc_id}::{heading}::{sub_id}::h3",
            text=sub_text,
            doc_id=meta.doc_id,
            title=meta.title,
            team=meta.team,
            section_heading=heading,
            subsection_id=sub_id,
            section_path=section_path,
            version=meta.version,
            date=meta.date,
            source_file=meta.source_file,
            chunk_level="h3",
          )
        )
      if not subs:
        chunks.append(
          Chunk(
            chunk_id=f"{h2_id}::h2",
            text=h2_text,
            doc_id=meta.doc_id,
            title=meta.title,
            team=meta.team,
            section_heading=heading,
            subsection_id="",
            section_path=heading,
            version=meta.version,
            date=meta.date,
            source_file=meta.source_file,
            chunk_level="h2",
          )
        )
    elif not is_handbook:
      pass

  if not is_handbook:
    return chunks

  if mode == "default":
    return chunks
  return chunks


def chunk_documents(documents_dir: Path, mode: ChunkingMode = "handbook_subsections") -> list[Chunk]:
  all_chunks: list[Chunk] = []
  for path in sorted(documents_dir.glob("*.md")):
    all_chunks.extend(chunk_document(path, mode=mode))
  return all_chunks