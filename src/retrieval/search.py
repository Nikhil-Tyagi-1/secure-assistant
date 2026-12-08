from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from sentence_transformers import CrossEncoder

from src.access.not_found import normalize_not_found_delay
from src.auth.keys import Team, visible_teams
from src.config import get_settings
from src.ingestion.indexer import EmbeddingModel, get_chroma_client


@dataclass
class RetrievedChunk:
  text: str
  doc_id: str
  title: str
  team: str
  section_heading: str
  subsection_id: str
  section_path: str
  score: float
  chunk_level: str


class KnowledgeStore:
  def __init__(self):
    settings = get_settings()
    self.client = get_chroma_client()
    self.collection = self.client.get_or_create_collection(settings.collection_name)
    self.settings = settings

  @staticmethod
  def _team_filter(team: Team) -> dict[str, Any]:
    allowed = list(visible_teams(team))
    return {"team": {"$in": allowed}}

  def search(self, query: str, team: Team, top_n: int | None = None) -> list[RetrievedChunk]:
    top_n = top_n or self.settings.rerank_top_n
    embedder = EmbeddingModel.get()
    query_vec = embedder.embed([query])[0]
    where = self._team_filter(team)
    result = self.collection.query(
      query_embeddings=[query_vec],
      n_results=self.settings.vector_top_k,
      where=where,
      include=["documents", "metadatas", "distances"],
    )
    docs = (result.get("documents") or [[]])[0]
    metas = (result.get("metadatas") or [[]])[0]
    dists = (result.get("distances") or [[]])[0]
    if not docs:
      return []

    pairs = []
    candidates: list[RetrievedChunk] = []
    for doc, meta, dist in zip(docs, metas, dists, strict=True):
      meta = meta or {}
      if meta.get("team") not in visible_teams(team):
        continue
      rc = RetrievedChunk(
        text=doc,
        doc_id=str(meta.get("doc_id", "")),
        title=str(meta.get("title", "")),
        team=str(meta.get("team", "")),
        section_heading=str(meta.get("section_heading", "")),
        subsection_id=str(meta.get("subsection_id", "")),
        section_path=str(meta.get("section_path", "")),
        score=1.0 - float(dist),
        chunk_level=str(meta.get("chunk_level", "")),
      )
      candidates.append(rc)
      pairs.append((query, doc))

    if not candidates:
      return []

    reranker = _get_reranker()
    scores = reranker.predict(pairs)
    ranked = sorted(zip(candidates, scores, strict=True), key=lambda x: x[1], reverse=True)
    out: list[RetrievedChunk] = []
    for rc, sc in ranked[:top_n]:
      rc.score = float(sc)
      out.append(rc)
    return out

  def list_sources(self, team: Team) -> list[dict[str, str]]:
    where = self._team_filter(team)
    result = self.collection.get(where=where, include=["metadatas"])
    metas = result.get("metadatas") or []
    seen: dict[str, str] = {}
    for meta in metas:
      if not meta:
        continue
      doc_id = str(meta.get("doc_id", ""))
      title = str(meta.get("title", ""))
      if doc_id and doc_id not in seen:
        seen[doc_id] = title
    return [{"doc_id": k, "title": v} for k, v in sorted(seen.items(), key=lambda x: x[1])]

  def get_document_section(
    self, team: Team, doc_id: str, section: str
  ) -> RetrievedChunk | None:
    normalize_not_found_delay()
    where: dict[str, Any] = {
      "$and": [
        {"doc_id": doc_id},
        self._team_filter(team),
      ]
    }
    result = self.collection.get(where=where, include=["documents", "metadatas"])
    docs = result.get("documents") or []
    metas = result.get("metadatas") or []
    section_key = section.strip().lower()
    best: RetrievedChunk | None = None
    for doc, meta in zip(docs, metas, strict=False):
      if not meta:
        continue
      if meta.get("team") not in visible_teams(team):
        continue
      heading = str(meta.get("section_heading", "")).lower()
      sub_id = str(meta.get("subsection_id", "")).lower()
      path = str(meta.get("section_path", "")).lower()
      match = (
        section_key in heading
        or section_key == sub_id
        or section_key in path
        or section_key.replace(" ", "-") in heading.replace(" ", "-")
      )
      if match:
        best = RetrievedChunk(
          text=doc,
          doc_id=str(meta.get("doc_id", "")),
          title=str(meta.get("title", "")),
          team=str(meta.get("team", "")),
          section_heading=str(meta.get("section_heading", "")),
          subsection_id=str(meta.get("subsection_id", "")),
          section_path=str(meta.get("section_path", "")),
          score=1.0,
          chunk_level=str(meta.get("chunk_level", "")),
        )
        break
    return best


@lru_cache
def _get_reranker() -> CrossEncoder:
  return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device="cpu")