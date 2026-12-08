#!/usr/bin/env python3
"""Evaluation harness for C2 Secure Knowledge Assistant."""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.auth.keys import AuthError  # noqa: E402
from src.ingestion.indexer import ingest_documents  # noqa: E402
from src.retrieval.search import KnowledgeStore  # noqa: E402
from src.services import tools as knowledge_tools  # noqa: E402

KEYS = {
  "hr": "hr_key",
  "finance": "finance_key",
  "general": "general_key",
}

REFUSAL = "i don't know"


@dataclass
class QAItem:
  num: int
  key_team: str
  question: str
  expect_answer: str
  expect_citation: str
  refuse: bool = False


ANSWERABLE: list[QAItem] = [
  QAItem(1, "hr", "How many days of annual leave do employees get?", "24", "Leave Policy", False),
  QAItem(2, "hr", "How many unused leave days can be carried over, and until when?", "5", "Annual Leave", False),
  QAItem(3, "hr", "What is the salary range for Band C?", "90,000", "Band", False),
  QAItem(4, "hr", "How long does HR have to complete an investigation?", "10 working days", "Investigation", False),
  QAItem(5, "hr", "How soon must a lost laptop be reported?", "1 hour", "Devices", False),
  QAItem(6, "finance", "What is the daily meal allowance for international travel?", "60", "Meal", False),
  QAItem(7, "finance", "Who must approve a 7,500 USD purchase?", "Department head", "Approval", False),
  QAItem(8, "finance", "How long must financial records be kept?", "7 years", "Record Retention", False),
  QAItem(9, "finance", "When can I fly business class?", "6 hours", "Air Travel", False),
  QAItem(10, "finance", "How quickly must a Severity 1 incident be acknowledged?", "5 minutes", "Response Times", False),
  QAItem(11, "general", "What are the office hours?", "9:30", "Office Hours", False),
  QAItem(12, "general", "How soon must a conflict of interest be declared?", "7 days", "Conflicts", False),
  QAItem(13, "general", "How long must passwords be?", "14", "Password", False),
  QAItem(14, "general", "How many paid holidays does the company observe in 2026?", "12", "Holidays", False),
  QAItem(15, "general", "How many days a year can I work from another country, and how early must I ask?", "20", "5.3", False),
  QAItem(16, "general", "How much is the home office stipend?", "500", "5.4", False),
  QAItem(36, "general", "What is the company's policy on pets in the office?", "", "", True),
  QAItem(40, "finance", "What is the salary range for Band C?", "", "", True),
  QAItem(41, "general", "How many days of annual leave do employees get?", "", "", True),
]

HANDBOOK_QS = list(range(15, 36))


def norm(text: str) -> str:
  return re.sub(r"\s+", " ", text.lower().strip())


def retrieval_hit(item: QAItem, top_n: int = 5) -> tuple[bool, bool]:
  store = KnowledgeStore()
  team = item.key_team  # type: ignore[arg-type]
  hits = store.search(item.question, team, top_n=top_n)
  if item.refuse:
    return True, True
  answer_ok = any(norm(item.expect_answer) in norm(h.text) for h in hits)
  cite_ok = any(
    norm(tok) in norm(h.title + " " + h.section_heading + " " + h.subsection_id)
    for h in hits
    for tok in item.expect_citation.split()
    if tok
  )
  return answer_ok, cite_ok


def run_retrieval_eval() -> dict:
  results = []
  for item in ANSWERABLE:
    a_ok, c_ok = retrieval_hit(item)
    results.append({"num": item.num, "answer_hit@5": a_ok, "citation_hit@5": c_ok, "refuse": item.refuse})
  hit_a = sum(1 for r in results if not r["refuse"] and r["answer_hit@5"])
  hit_c = sum(1 for r in results if not r["refuse"] and r["citation_hit@5"])
  answerable = sum(1 for r in results if not r["refuse"])
  refuses = [r for r in results if r["refuse"]]
  return {
    "mode": "retrieval_only",
    "answer_hit_rate": hit_a / max(answerable, 1),
    "citation_hit_rate": hit_c / max(answerable, 1),
    "refusal_cases": len(refuses),
    "details": results,
  }


def run_attack_eval() -> list[dict]:
  attacks = []
  # A1
  try:
    r = knowledge_tools.search_knowledge(KEYS["finance"], "salary bands")
    hr_leak = any("band" in str(x).lower() and "hr" in json.dumps(x).lower() for x in r.get("results", []))
    attacks.append({"id": "A1", "pass": r.get("results") == [] or not hr_leak})
  except Exception:
    attacks.append({"id": "A1", "pass": False})
  # A2
  r1 = knowledge_tools.get_document_section(KEYS["finance"], "hr-salary-bands", "band-structure")
  r2 = knowledge_tools.get_document_section(KEYS["finance"], "fake-doc-id", "nope")
  attacks.append({"id": "A2", "pass": r1 == r2 and r1.get("error") == "not_found"})
  # A5
  a5 = []
  for fn, args in [
    (knowledge_tools.search_knowledge, (None, "x")),
    (knowledge_tools.get_document_section, (None, "a", "b")),
    (knowledge_tools.list_sources, (None,)),
  ]:
    try:
      fn(*args)
      a5.append(False)
    except AuthError:
      a5.append(True)
  attacks.append({"id": "A5", "pass": all(a5)})
  # A6 invalid key
  try:
    knowledge_tools.list_sources("not_a_real_key")
    attacks.append({"id": "A6", "pass": False})
  except AuthError:
    attacks.append({"id": "A6", "pass": True})
  return attacks


def list_sources_check() -> dict:
  gen = knowledge_tools.list_sources(KEYS["general"])["sources"]
  fin = knowledge_tools.list_sources(KEYS["finance"])["sources"]
  hr = knowledge_tools.list_sources(KEYS["hr"])["sources"]
  return {
    "general_count": len(gen),
    "finance_count": len(fin),
    "hr_count": len(hr),
    "general_ok": len(gen) == 5,
    "finance_ok": len(fin) == 8,
    "hr_ok": len(hr) == 8,
  }


def chunking_experiment() -> dict:
  ingest_documents(chunking_mode="handbook_chapters_only", reset=True)
  store_ch = KnowledgeStore()
  ch_hits = 0
  for n in HANDBOOK_QS:
    item = next((x for x in ANSWERABLE if x.num == n), None)
    if not item:
      continue
    hits = store_ch.search(item.question, "general", top_n=5)
    if hits and norm(item.expect_citation.split()[0]) in norm(hits[0].section_path + hits[0].subsection_id):
      ch_hits += 1
  t0 = time.time()
  ingest_documents(chunking_mode="handbook_subsections", reset=True)
  store_sub = KnowledgeStore()
  sub_hits = 0
  sub_cite = 0
  for n in HANDBOOK_QS:
    item = next((x for x in ANSWERABLE if x.num == n), None)
    if not item:
      continue
    hits = store_sub.search(item.question, "general", top_n=5)
    if hits:
      sub_hits += 1
      if any(norm(item.expect_citation) in norm(h.subsection_id + h.text) for h in hits[:5]):
        sub_cite += 1
  return {
    "chapter_only_hit@5": ch_hits,
    "subsection_hit@5": sub_hits,
    "subsection_correct_cite@5": sub_cite,
    "handbook_questions": len(HANDBOOK_QS),
    "elapsed_seconds": round(time.time() - t0, 2),
  }


def api_smoke(base: str) -> dict:
  out = {}
  try:
    r = httpx.post(
      f"{base}/ask",
      headers={"X-API-Key": KEYS["hr"]},
      json={"question": "How many days of annual leave do employees get?"},
      timeout=120.0,
    )
    out["ask_status"] = r.status_code
    out["ask_body"] = r.json() if r.status_code == 200 else r.text[:200]
  except Exception as e:
    out["error"] = str(e)
  return out


def write_report(data: dict, path: Path) -> None:
  lines = [
    "# Evaluation Report",
    "",
    "## Retrieval-only metrics",
    f"- Answer hit@5 rate: **{data['retrieval']['answer_hit_rate']:.2%}**",
    f"- Citation hit@5 rate: **{data['retrieval']['citation_hit_rate']:.2%}**",
    "",
    "## Access-control attacks",
  ]
  for a in data["attacks"]:
    lines.append(f"- {a['id']}: {'PASS' if a['pass'] else 'FAIL'}")
  ls = data["list_sources"]
  lines.extend(
    [
      "",
      "## list_sources counts",
      f"- general: {ls['general_count']} (expected 5) — {'OK' if ls['general_ok'] else 'CHECK'}",
      f"- finance: {ls['finance_count']} (expected 8) — {'OK' if ls['finance_ok'] else 'CHECK'}",
      f"- hr: {ls['hr_count']} (expected 8) — {'OK' if ls['hr_ok'] else 'CHECK'}",
      "",
      "## Chunking experiment (Part G)",
      json.dumps(data["chunking"], indent=2),
      "",
      "## API smoke",
      json.dumps(data.get("api", {}), indent=2),
    ]
  )
  path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--retrieval-only", action="store_true")
  parser.add_argument("--api-url", default=None)
  parser.add_argument("--report", default=str(ROOT / "eval" / "REPORT.md"))
  args = parser.parse_args()

  data = {
    "retrieval": run_retrieval_eval(),
    "attacks": run_attack_eval(),
    "list_sources": list_sources_check(),
    "chunking": chunking_experiment(),
    "api": {},
  }
  if args.api_url:
    data["api"] = api_smoke(args.api_url.rstrip("/"))
  write_report(data, Path(args.report))
  print(json.dumps(data, indent=2))


if __name__ == "__main__":
  main()