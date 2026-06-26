from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # ChromaDB
    chroma_persist_dir: str = "./chroma_data"
    default_collection: str = "documents"

    # Chunking defaults
    default_chunk_size: int = 512
    default_chunk_overlap: int = 64

    # Embedding model (lightweight, no GPU needed)
    embedding_model: str = "all-MiniLM-L6-v2"

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    log_level: str = "info"


settings = Settings()
