from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from src.agent.graph import run_agent
from src.audit.logger import AuditLogger
from src.auth.keys import AuthError, resolve_team
from src.services import tools as knowledge_tools

app = FastAPI(title="Secure Knowledge Assistant", version="0.1.0")


class AskRequest(BaseModel):
  question: str = Field(min_length=1)


class AskResponse(BaseModel):
  answer: str
  citations: list[dict]


def _key_header(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> str:
  if not x_api_key:
    raise HTTPException(status_code=401, detail="Missing API key")
  try:
    resolve_team(x_api_key)
  except AuthError as e:
    raise HTTPException(status_code=e.status_code, detail=str(e)) from e
  return x_api_key


@app.get("/health")
def health() -> dict:
  return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(body: AskRequest, x_api_key: str = Header(alias="X-API-Key")) -> AskResponse:
  try:
    team = resolve_team(x_api_key)
  except AuthError as e:
    raise HTTPException(status_code=e.status_code, detail=str(e)) from e
  audit = AuditLogger()
  result = run_agent(team, body.question, audit=audit)
  return AskResponse(**result)


@app.post("/tools/search_knowledge")
def http_search_knowledge(
  body: dict,
  x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
  try:
    return knowledge_tools.search_knowledge(x_api_key, body.get("query", ""))
  except AuthError as e:
    raise HTTPException(status_code=e.status_code, detail=str(e)) from e


@app.post("/tools/get_document_section")
def http_get_document_section(
  body: dict,
  x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
  try:
    return knowledge_tools.get_document_section(
      x_api_key,
      body.get("doc_id", ""),
      body.get("section", ""),
    )
  except AuthError as e:
    raise HTTPException(status_code=e.status_code, detail=str(e)) from e


@app.post("/tools/list_sources")
def http_list_sources(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> dict:
  try:
    return knowledge_tools.list_sources(x_api_key)
  except AuthError as e:
    raise HTTPException(status_code=e.status_code, detail=str(e)) from e