import json
import os

from mcp.server.fastmcp import FastMCP

from src.auth.keys import AuthError
from src.services import tools as knowledge_tools

mcp = FastMCP("Secure Knowledge Assistant")


def _api_key() -> str | None:
  return os.environ.get("KNOWLEDGE_API_KEY")


def _auth_error_result() -> str:
  return json.dumps({"error": "unauthorized", "status": 401})


@mcp.tool()
def search_knowledge(query: str) -> str:
  """Search company knowledge base with citations metadata."""
  try:
    result = knowledge_tools.search_knowledge(_api_key(), query)
    return json.dumps(result)
  except AuthError:
    return _auth_error_result()


@mcp.tool()
def get_document_section(doc_id: str, section: str) -> str:
  """Fetch a document section by doc_id and section name or subsection id."""
  try:
    result = knowledge_tools.get_document_section(_api_key(), doc_id, section)
    return json.dumps(result)
  except AuthError:
    return _auth_error_result()


@mcp.tool()
def list_sources() -> str:
  """List document sources visible to the authenticated team."""
  try:
    result = knowledge_tools.list_sources(_api_key())
    return json.dumps(result)
  except AuthError:
    return _auth_error_result()


def main() -> None:
  mcp.run(transport="stdio")


if __name__ == "__main__":
  main()