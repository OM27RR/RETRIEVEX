"""Centralized configuration for the MWI Agentic RAG system."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openai_api_key: str = ""
    openai_llm_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"
    hf_embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_provider: str = "openai"  # "openai" or "huggingface"
    embedding_dim: int = 1536

    project_root: Path = Path(__file__).resolve().parent.parent
    dataset_dir: Path = Path("data/mwi_dataset")
    chroma_dir: Path = Path("storage/chroma_db")
    parent_store_path: Path = Path("storage/parent_docs.json")

    chunk_size: int = 800
    chunk_overlap: int = 120
    retriever_top_k: int = 12
    rerank_top_n: int = 6
    similarity_threshold: float = 0.25

    def resolved_dataset_dir(self) -> Path:
        return self.dataset_dir if self.dataset_dir.is_absolute() else self.project_root / self.dataset_dir

    def resolved_chroma_dir(self) -> Path:
        return self.chroma_dir if self.chroma_dir.is_absolute() else self.project_root / self.chroma_dir

    def resolved_parent_store_path(self) -> Path:
        return (
            self.parent_store_path
            if self.parent_store_path.is_absolute()
            else self.project_root / self.parent_store_path
        )


def get_settings() -> Settings:
    """Return a loaded Settings instance."""
    return Settings()
