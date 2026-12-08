from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI

from src.config import get_settings


def get_chat_model() -> BaseChatModel:
  settings = get_settings()
  if not settings.google_api_key:
    raise RuntimeError("GOOGLE_API_KEY is required for the agent")
  return ChatGoogleGenerativeAI(
    model=settings.gemini_model,
    google_api_key=settings.google_api_key,
    temperature=0.1,
    # timeout=30,
    max_retries=2,
  )