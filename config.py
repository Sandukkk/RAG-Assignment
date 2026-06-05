from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    openai_api_key: str
    qdrant_storage_path: str = "./qdrant_storage"
    qdrant_collection: str = "documents"
    qdrant_collection_cosine: str = "rag_cosine"
    qdrant_collection_dot: str = "rag_dot"
    redis_url: str = "redis://localhost:6379"
    metadata_db_path: str = "./metadata.db"
    bookings_db_path: str = "./bookings.db"
    smtp_host: str = "smtp.gmail.com"
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""
    confirmation_email_to: str = ""

    class Config:
        env_file = ".env"


settings = Settings()
