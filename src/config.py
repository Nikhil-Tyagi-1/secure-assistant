from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    google_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    chroma_path: str = "./data/chroma"
    documents_path: str = "./data/documents"
    api_keys_path: str = "./config/api_keys.yaml"
    audit_log_path: str = "./data/audit.log.jsonl"
    chunking_mode: str = "handbook_subsections"
    collection_name: str = "knowledge"
    vector_top_k: int = 20
    rerank_top_n: int = 5
    refusal_message: str = "I don't know."


@lru_cache
def get_settings() -> Settings:
    return Settings()


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent