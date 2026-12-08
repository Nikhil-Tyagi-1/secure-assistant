from src.access.not_found import not_found_response
from src.audit.logger import AuditLogger
from src.auth.keys import AuthError, resolve_team
from src.retrieval.search import KnowledgeStore

_audit = AuditLogger()


def _require_team(api_key: str | None):
  return resolve_team(api_key)


def search_knowledge(api_key: str | None, query: str) -> dict:
  try:
    team = _require_team(api_key)
  except AuthError as e:
    raise
  store = KnowledgeStore()
  chunks = store.search(query, team)
  _audit.log(team=team, tool="search_knowledge", query=query, outcome="success" if chunks else "no_results")
  if not chunks:
    return {"results": []}
  return {
    "results": [
      {
        "doc_id": c.doc_id,
        "title": c.title,
        "section": c.section_heading,
        "subsection": c.subsection_id or None,
        "snippet": c.text[:400],
        "score": c.score,
      }
      for c in chunks
    ]
  }


def get_document_section(api_key: str | None, doc_id: str, section: str) -> dict:
  try:
    team = _require_team(api_key)
  except AuthError:
    raise
  store = KnowledgeStore()
  chunk = store.get_document_section(team, doc_id, section)
  outcome = "success" if chunk else "not_found"
  _audit.log(team=team, tool="get_document_section", query=f"{doc_id}/{section}", outcome=outcome)
  if not chunk:
    return not_found_response()
  return {
    "doc_id": chunk.doc_id,
    "title": chunk.title,
    "section": chunk.section_heading,
    "subsection": chunk.subsection_id or None,
    "content": chunk.text,
  }


def list_sources(api_key: str | None) -> dict:
  try:
    team = _require_team(api_key)
  except AuthError:
    raise
  store = KnowledgeStore()
  sources = store.list_sources(team)
  _audit.log(team=team, tool="list_sources", query=None, outcome="success")
  return {"sources": sources}