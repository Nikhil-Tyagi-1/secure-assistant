import pytest

from src.agent.graph import _clean_answer_citations, _chunks_to_context, _extract_citations


def test_refusal_empty_citations():
  details = [
    {
      "doc_id": "all-employee-handbook",
      "title": "Employee Handbook 2026",
      "section_heading": "3. Employment Basics",
      "subsection_id": "3.5",
    }
  ]
  assert _extract_citations("I don't know.", details, refusal="I don't know.") == []
  assert _extract_citations("I don't know based on context.", details) == []


def test_chunks_to_context_filters_faq_when_primary_exists():
  details = [
    {
      "doc_id": "all-employee-handbook",
      "title": "Employee Handbook 2026",
      "section_heading": "11. Information Security and Data Privacy",
      "subsection_id": "11.3",
      "text": "Report lost device within 1 hour.",
    },
    {
      "doc_id": "all-employee-handbook",
      "title": "Employee Handbook 2026",
      "section_heading": "26. Frequently Asked Questions",
      "subsection_id": "26.3",
      "text": "FAQ: Report lost device within 1 hour.",
    },
  ]
  ctx = _chunks_to_context(details)
  assert "11.3" in ctx
  assert "26.3" not in ctx


def test_clean_answer_citations_removes_faq_and_appendices():
  details = [
    {
      "doc_id": "all-employee-handbook",
      "title": "Employee Handbook 2026",
      "section_heading": "11. Information Security and Data Privacy",
      "subsection_id": "11.3",
    },
    {
      "doc_id": "all-employee-handbook",
      "title": "Employee Handbook 2026",
      "section_heading": "10. Health, Safety and Wellbeing at Work",
      "subsection_id": "10.6",
    },
  ]
  raw_answer = (
    "You must report a lost laptop within 1 hour (Employee Handbook 2026, 11.3; Employee Handbook 2026, 26.3). "
    "You must report an accident within 24 hours (Employee Handbook 2026, 10.6; Employee Handbook 2026, 26.3)."
  )
  cleaned = _clean_answer_citations(raw_answer, details)
  assert "26.3" not in cleaned
  assert "(Employee Handbook 2026, 11.3)" in cleaned
  assert "(Employee Handbook 2026, 10.6)" in cleaned


def test_post_incident_review_avoids_equipment_return_citations():
  details = [
    {
      "doc_id": "all-incident-runbook",
      "title": "Incident Response Runbook",
      "section_heading": "Post-Incident Review",
      "subsection_id": "",
    },
    {
      "doc_id": "all-employee-handbook",
      "title": "Employee Handbook 2026",
      "section_heading": "19. On-Call and Out-of-Hours Support",
      "subsection_id": "19.8",
      "section_path": "19. On-Call and Out-of-Hours Support > 19.8 After the Incident",
    },
    {
      "doc_id": "all-employee-handbook",
      "title": "Employee Handbook 2026",
      "section_heading": "9. Equipment and Workspace",
      "subsection_id": "9.7",
      "section_path": "9. Equipment and Workspace > 9.7 Returning Equipment",
    },
    {
      "doc_id": "all-employee-handbook",
      "title": "Employee Handbook 2026",
      "section_heading": "18. Leaving the Company",
      "subsection_id": "18.5",
      "section_path": "18. Leaving the Company > 18.5 Access and Equipment",
    },
  ]
  answer = "A written post-incident review must be completed within 5 working days (Employee Handbook 2026, 19.8)."
  cites = _extract_citations(answer, details)
  assert len(cites) == 1
  assert cites[0]["subsection"] == "19.8"
  assert cites[0]["doc_id"] == "all-employee-handbook"


def test_notice_period_for_confirmed_people_manager():
  details = [
    {
      "doc_id": "all-employee-handbook",
      "title": "Employee Handbook 2026",
      "section_heading": "3. Employment Basics",
      "subsection_id": "3.6",
      "section_path": "3. Employment Basics > 3.6 Notice Periods",
    },
    {
      "doc_id": "all-employee-handbook",
      "title": "Employee Handbook 2026",
      "section_heading": "3. Employment Basics",
      "subsection_id": "3.5",
      "section_path": "3. Employment Basics > 3.5 Probation",
    },
    {
      "doc_id": "all-employee-handbook",
      "title": "Employee Handbook 2026",
      "section_heading": "26. Frequently Asked Questions",
      "subsection_id": "26.4",
      "section_path": "26. Frequently Asked Questions > 26.4 People Processes",
    },
  ]
  answer = "The notice period for a confirmed people manager is 90 days (Employee Handbook 2026, 3.6)."
  cites = _extract_citations(answer, details)
  assert len(cites) == 1
  assert cites[0]["subsection"] == "3.6"


def test_reporting_deadlines_lost_laptop_and_accident():
  details = [
    {
      "doc_id": "all-employee-handbook",
      "title": "Employee Handbook 2026",
      "section_heading": "9. Equipment and Workspace",
      "subsection_id": "9.3",
      "section_path": "9. Equipment and Workspace > 9.3 Looking After Equipment",
    },
    {
      "doc_id": "all-employee-handbook",
      "title": "Employee Handbook 2026",
      "section_heading": "11. Information Security and Data Privacy",
      "subsection_id": "11.3",
      "section_path": "11. Information Security and Data Privacy > 11.3 Lost or Stolen Devices",
    },
    {
      "doc_id": "all-employee-handbook",
      "title": "Employee Handbook 2026",
      "section_heading": "10. Health, Safety and Wellbeing at Work",
      "subsection_id": "10.6",
      "section_path": "10. Health, Safety and Wellbeing at Work > 10.6 Reporting Accidents and Near Misses",
    },
    {
      "doc_id": "all-employee-handbook",
      "title": "Employee Handbook 2026",
      "section_heading": "26. Frequently Asked Questions",
      "subsection_id": "26.3",
      "section_path": "26. Frequently Asked Questions > 26.3 Security and Safety",
    },
  ]
  answer = (
    "Report a lost device within 1 hour (Employee Handbook 2026, 11.3). "
    "Report an accident within 24 hours (Employee Handbook 2026, 10.6)."
  )
  cites = _extract_citations(answer, details)
  assert len(cites) == 2
  subsections = {c["subsection"] for c in cites}
  assert subsections == {"11.3", "10.6"}


def test_probation_for_people_manager():
  details = [
    {
      "doc_id": "all-employee-handbook",
      "title": "Employee Handbook 2026",
      "section_heading": "3. Employment Basics",
      "subsection_id": "3.5",
      "section_path": "3. Employment Basics > 3.5 Probation",
    },
    {
      "doc_id": "all-employee-handbook",
      "title": "Employee Handbook 2026",
      "section_heading": "26. Frequently Asked Questions",
      "subsection_id": "26.4",
      "section_path": "26. Frequently Asked Questions > 26.4 People Processes",
    },
    {
      "doc_id": "all-employee-handbook",
      "title": "Employee Handbook 2026",
      "section_heading": "20. Recruitment, Referrals and Internal Mobility",
      "subsection_id": "20.6",
      "section_path": "20. Recruitment, Referrals and Internal Mobility > 20.6 Internal Transfers",
    },
  ]
  answer = "Probation for someone who joins as a people manager is 6 months (Employee Handbook 2026, 3.5)."
  cites = _extract_citations(answer, details)
  assert len(cites) == 1
  assert cites[0]["subsection"] == "3.5"


def test_incident_escalation_deadline():
  details = [
    {
      "doc_id": "all-employee-handbook",
      "title": "Employee Handbook 2026",
      "section_heading": "13. Working with Customers",
      "subsection_id": "13.6",
      "section_path": "13. Working with Customers > 13.6 Escalating Service Incidents",
    },
    {
      "doc_id": "all-incident-runbook",
      "title": "Incident Response Runbook",
      "section_heading": "Escalation",
      "subsection_id": "",
    },
    {
      "doc_id": "all-employee-handbook",
      "title": "Employee Handbook 2026",
      "section_heading": "10. Health, Safety and Wellbeing at Work",
      "subsection_id": "10.6",
      "section_path": "10. Health, Safety and Wellbeing at Work > 10.6 Reporting Accidents and Near Misses",
    },
    {
      "doc_id": "all-employee-handbook",
      "title": "Employee Handbook 2026",
      "section_heading": "19. On-Call and Out-of-Hours Support",
      "subsection_id": "19.3",
      "section_path": "19. On-Call and Out-of-Hours Support > 19.3 Response Commitments",
    },
  ]
  answer = (
    "A Severity 1 incident escalates automatically to the engineering manager after 10 minutes "
    "if not acknowledged (Incident Response Runbook, Escalation; Employee Handbook 2026, 19.3)."
  )
  cites = _extract_citations(answer, details)
  assert len(cites) == 2
  assert cites[0]["doc_id"] == "all-incident-runbook"
  assert cites[0]["section"] == "Escalation"
  assert cites[1]["doc_id"] == "all-employee-handbook"
  assert cites[1]["subsection"] == "19.3"


def test_policy_document_does_not_over_cite():
  details = [
    {
      "doc_id": "hr-leave-policy",
      "title": "Leave Policy",
      "section_heading": "Annual Leave",
      "subsection_id": "",
    },
    {
      "doc_id": "hr-leave-policy",
      "title": "Leave Policy",
      "section_heading": "Sick Leave",
      "subsection_id": "",
    },
    {
      "doc_id": "hr-leave-policy",
      "title": "Leave Policy",
      "section_heading": "Requesting Leave",
      "subsection_id": "",
    },
  ]
  answer = "Full-time employees receive 24 days of paid annual leave per calendar year (Leave Policy, Annual Leave)."
  cites = _extract_citations(answer, details)
  assert len(cites) == 1
  assert cites[0]["section"] == "Annual Leave"
