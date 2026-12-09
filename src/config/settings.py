# config/settings.py

from qdrant_client import QdrantClient
from pydantic import BaseModel, Field, ConfigDict
from pydantic_settings import BaseSettings, SettingsConfigDict
from functools import lru_cache

class EmbeddingConfig(BaseModel):
    """
    Configuration for the embedding model.

    """

    model_name: str = "models\\embedding_ml\\all-MiniLM-L6-v2"
    batch_size: int = 256

class SparseConfig(BaseModel):
    """
    Configuration for the sparse model.
    """

    model_name: str = "Qdrant/bm25"


class VectorStore(BaseModel):
    """
    Configuration for the vector store.
    """
    model_config = ConfigDict(
        arbitrary_types_allowed=True
    )
    client: QdrantClient = QdrantClient(url="http://localhost:6333", prefer_grpc=True, timeout=120) 
    collection_name: str = '9jalawya'

class RerankerConfig(BaseModel):
    """
    Configuration for the reranker.
    """

    model_name: str = "models\\reranker_ml\\ms-marco-MiniLM-L-6-v2" 

class LLMConfig(BaseModel):
    """
    Configuration for the LLM model.
    """

    model: str = "gemini-2.5-flash-lite"
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    max_output_tokens: int = Field(default=1024, gt=0)
    google_api_key: str

class Settings(BaseSettings):
    """
    Application settings.
    """

    embeddings: EmbeddingConfig = Field(default_factory = EmbeddingConfig)
    sparse: SparseConfig = Field(default_factory = SparseConfig)
    vectorstore: VectorStore = Field(default_factory = VectorStore)
    reranker: RerankerConfig = Field(default_factory = RerankerConfig)
    llm: LLMConfig = Field(default_factory = LLMConfig)
    model_config = SettingsConfigDict(
        env_file="src\.env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        extra="ignore",
    )
    
@lru_cache
def get_settings() -> Settings:
    return Settings()

allowed_domains = ['placng.org', 'placbillstrack.org', 'nass.gov.ng', 'justice.gov.ng',
'lawnigeria.com', 'supremecourt.gov.ng', 'courtofappeal.gov.ng',
'fhc.gov.ng', 'nicnadr.gov.ng', 'lagosjudiciary.gov.ng', 'nigerianlawguru.com',
'nigerianbar.org.ng', 'nials.edu.ng', 'cac.gov.ng', 'cbn.gov.ng', 'sec.gov.ng',
'ndpc.gov.ng', 'ncc.gov.ng']

# Codes from the Interactions API error reference
RETRYABLE_CODES = {
    "rate_limit_exceeded", "too_many_requests", "api_error",
    "service_unavailable", "deadline_exceeded",
}
NO_RETRY_CODES = {"quota_exceeded", "payment_required", "authentication", "invalid_request"}
BLOCKED_CODES = {
    "safety", "recitation", "language", "prohibited_content",
    "spii", "blocklist", "content_blocked", "jailbreak",
}
RETRYABLE_STATUS = {429, 500, 503, 504}