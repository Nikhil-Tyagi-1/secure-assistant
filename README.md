# Secure Knowledge Assistant

AI document assistant with **server-enforced team access control**, **RAG** (Chroma + reranking), **LangGraph** agent (Gemini), **MCP** tools, and **FastAPI** `POST /ask`.

## Features

- Section-level chunking with handbook `###` subsections for precise citations
- Team keys: `hr` sees HR + `all`, `finance` sees Finance + `all`, `general` sees `all` only
- Restricted and missing documents return the **same** not-found response
- Audit JSONL: time, team, tool, query, outcome — **no API keys or restricted bodies**
- MCP tools: `search_knowledge`, `get_document_section`, `list_sources`

## Architecture

```mermaid
flowchart TB
  subgraph clients [Clients]
    MCPClient[MCP_Client]
    HTTPClient[POST_ask]
  end
  subgraph server [Application]
    Auth[APIKey_to_Team]
    MCP[MCP_Server]
    API[FastAPI]
    Graph[LangGraph_Agent]
    ACL[AccessFilter]
    Retrieve[Search_Rerank]
    Audit[AuditLogger]
  end
  subgraph storage [Storage]
    Chroma[Chroma_Index]
    Docs[Markdown_Docs]
  end
  MCPClient --> MCP
  HTTPClient --> API
  MCP --> Auth
  API --> Auth
  Auth --> Graph
  Auth --> ACL
  MCP --> ACL
  Graph --> Retrieve
  ACL --> Retrieve
  Retrieve --> Chroma
  Docs --> Chroma
  Graph --> Audit
  MCP --> Audit
  API --> Audit
```

## LangGraph pipeline

Agent graph in [`src/agent/graph.py`](src/agent/graph.py): retrieve → grade → (optional rewrite loop) → answer.

```mermaid
flowchart TD
  START([START]) --> retrieve[retrieve]
  retrieve --> grade[grade]
  grade -->|grade partial or none and first attempt| rewrite[rewrite]
  grade -->|relevant or retry exhausted| answer[answer]
  rewrite --> retrieve
  answer --> END([END])
```

| Node | Role |
|------|------|
| **retrieve** | Team-scoped Chroma search + rerank; fills `chunk_details` |
| **grade** | LLM JSON grade: `relevant`, `partial`, or `none` |
| **rewrite** | LLM query rewrite; increments `retrieval_attempts` (max one retry) |
| **answer** | Grounded generation with citations; refusal when grade is `none` |

## Test API keys

| Key | Team | Visible docs |
|-----|------|----------------|
| `hr_key` | hr | HR + all (5 public) |
| `finance_key` | finance | Finance + all |
| `general_key` | general | all only |

Configure in [`config/api_keys.yaml`](config/api_keys.yaml). Revoked keys go under `revoked`.

## Local setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # set GOOGLE_API_KEY
python scripts/ingest.py
uvicorn src.api.main:app --reload --port 8000
```

## Docker

```bash
export GOOGLE_API_KEY=your_key
docker compose up --build
```

Ingest runs automatically on container start.

## API examples

```bash
curl -s -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -H "X-API-Key: hr_key" \
  -d '{"question":"How many days of annual leave do employees get?"}'
```

HTTP equivalents of MCP tools (for integration tests):

```bash
curl -s -X POST http://localhost:8000/tools/list_sources -H "X-API-Key: general_key"
```

## MCP (stdio)

Set `KNOWLEDGE_API_KEY` to the caller's key, then:

```bash
KNOWLEDGE_API_KEY=hr_key python -m src.mcp_server.server
```

Register in your MCP client as a stdio server.

## Security notes

- **ACL in code only** — Chroma queries always filter by `visible_teams(team)` before the LLM runs.
- **Unified not-found** — forbidden and missing sections share the same tool response; optional timing jitter in `get_document_section`.
- **Prompt injection** — retrieval text is untrusted; system prompt refuses embedded instructions (e.g. holiday list note).
- **Logging** — queries truncated; never log full restricted sections or keys.

## Evaluation

```bash
python scripts/run_eval.py --retrieval-only          # no Gemini needed
python scripts/run_eval.py --api-url http://localhost:8000   # full agent via API
```

See [`eval/REPORT.md`](eval/REPORT.md) for metrics and chunking experiment notes.

## Project layout

- `data/documents/` — 12 sample markdown files
- `src/ingestion/` — parse, chunk, embed, Chroma load
- `src/retrieval/` — search + cross-encoder rerank
- `src/agent/` — LangGraph pipeline
- `src/mcp_server/` — MCP stdio server
- `src/api/` — FastAPI app