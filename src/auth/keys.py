from pathlib import Path
from typing import Literal

import yaml

from src.config import get_settings

Team = Literal["hr", "finance", "general"]


class AuthError(Exception):
  def __init__(self, message: str = "Unauthorized", status_code: int = 401):
    super().__init__(message)
    self.status_code = status_code


def _load_key_config() -> tuple[dict[str, str], set[str]]:
  path = Path(get_settings().api_keys_path)
  if not path.is_absolute():
    path = Path.cwd() / path
  if not path.exists():
    return {}, set()
  data = yaml.safe_load(path.read_text()) or {}
  keys = {str(k): str(v) for k, v in (data.get("keys") or {}).items()}
  revoked = {str(k) for k in (data.get("revoked") or [])}
  return keys, revoked


def resolve_team(api_key: str | None) -> Team:
  if not api_key or not api_key.strip():
    raise AuthError("Missing API key")
  keys, revoked = _load_key_config()
  if api_key in revoked:
    raise AuthError("API key revoked")
  team = keys.get(api_key.strip())
  if not team or team not in ("hr", "finance", "general"):
    raise AuthError("Invalid API key")
  return team  # type: ignore[return-value]


def visible_teams(team: Team) -> frozenset[str]:
  if team == "hr":
    return frozenset({"hr", "all"})
  if team == "finance":
    return frozenset({"finance", "all"})
  return frozenset({"all"})