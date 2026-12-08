import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import get_settings


class AuditLogger:
  def __init__(self, path: str | None = None):
    self.path = Path(path or get_settings().audit_log_path)
    if not self.path.is_absolute():
      self.path = Path.cwd() / self.path
    self.path.parent.mkdir(parents=True, exist_ok=True)

  def log(
    self,
    *,
    team: str,
    tool: str,
    query: str | None = None,
    outcome: str,
    doc_ids: list[str] | None = None,
    extra: dict[str, Any] | None = None,
  ) -> None:
    entry = {
      "timestamp": datetime.now(timezone.utc).isoformat(),
      "team": team,
      "tool": tool,
      "query": (query or "")[:500],
      "outcome": outcome,
      "doc_ids": doc_ids or [],
    }
    if extra:
      entry["extra"] = {k: v for k, v in extra.items() if k != "api_key"}
    with self.path.open("a", encoding="utf-8") as f:
      f.write(json.dumps(entry, ensure_ascii=False) + "\n")