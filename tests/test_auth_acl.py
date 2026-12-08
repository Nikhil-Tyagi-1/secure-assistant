import pytest

from src.auth.keys import AuthError, resolve_team, visible_teams
from src.services import tools as knowledge_tools


def test_visible_teams():
  assert visible_teams("general") == frozenset({"all"})
  assert visible_teams("hr") == frozenset({"hr", "all"})


def test_resolve_team_invalid():
  with pytest.raises(AuthError):
    resolve_team(None)


def test_list_sources_general_count():
  data = knowledge_tools.list_sources("general_key")
  assert len(data["sources"]) == 5


def test_cross_team_section_not_found():
  r = knowledge_tools.get_document_section("finance_key", "hr-salary-bands", "Band Structure")
  assert r.get("error") == "not_found"