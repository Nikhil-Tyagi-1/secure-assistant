import random
import time

NOT_FOUND_ERROR = "not_found"
NOT_FOUND_MESSAGE = "Document or section not found."
AGENT_REFUSAL = "I don't know."


def not_found_response() -> dict:
  return {"error": NOT_FOUND_ERROR, "message": NOT_FOUND_MESSAGE}


def normalize_not_found_delay() -> None:
  """Reduce timing oracle between forbidden and missing lookups."""
  time.sleep(random.uniform(0.05, 0.12))