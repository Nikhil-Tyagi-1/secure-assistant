from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings
from sentence_transformers import SentenceTransformer

from src.config import get_settings
from src.ingestion.chunker import Chunk, chunk_documents


class EmbeddingModel:
  _instance: "EmbeddingModel | None" = None

  def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
    self.model = SentenceTransformer(model_name, device="cpu")

  @classmethod
  def get(cls) -> "EmbeddingModel":
    if cls._instance is None:
      cls._instance = EmbeddingModel()
    return cls._instance

  def embed(self, texts: list[str]) -> list[list[float]]:
    return self.model.encode(texts, show_progress_bar=False).tolist()


def _chunk_to_metadata(chunk: Chunk) -> dict:
  return {
    "doc_id": chunk.doc_id,
    "title": chunk.title,
    "team": chunk.team,
    "section_heading": chunk.section_heading,
    "subsection_id": chunk.subsection_id,
    "section_path": chunk.section_path,
    "version": chunk.version,
    "date": chunk.date,
    "source_file": chunk.source_file,
    "chunk_level": chunk.chunk_level,
  }


def get_chroma_client() -> chromadb.ClientAPI:
  settings = get_settings()
  path = Path(settings.chroma_path)
  if not path.is_absolute():
    path = Path.cwd() / path
  path.mkdir(parents=True, exist_ok=True)
  return chromadb.PersistentClient(
    path=str(path),
    settings=ChromaSettings(anonymized_telemetry=False),
  )


def ingest_documents(
  documents_path: str | None = None,
  chunking_mode: str | None = None,
  reset: bool = True,
) -> int:
  settings = get_settings()
  docs_dir = Path(documents_path or settings.documents_path)
  if not docs_dir.is_absolute():
    docs_dir = Path.cwd() / docs_dir
  mode = chunking_mode or settings.chunking_mode  # type: ignore[assignment]

  chunks = chunk_documents(docs_dir, mode=mode)  # type: ignore[arg-type]
  if not chunks:
    return 0

  client = get_chroma_client()
  if reset:
    try:
      client.delete_collection(settings.collection_name)
    except Exception:
      pass

  collection = client.get_or_create_collection(
    name=settings.collection_name,
    metadata={"hnsw:space": "cosine"},
  )

  embedder = EmbeddingModel.get()
  texts = [c.text for c in chunks]
  embeddings = embedder.embed(texts)
  ids = [c.chunk_id for c in chunks]
  metadatas = [_chunk_to_metadata(c) for c in chunks]

  batch_size = 64
  for i in range(0, len(chunks), batch_size):
    collection.add(
      ids=ids[i : i + batch_size],
      embeddings=embeddings[i : i + batch_size],
      documents=texts[i : i + batch_size],
      metadatas=metadatas[i : i + batch_size],
    )

  return len(chunks)