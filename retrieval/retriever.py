# src/retrieval/retriever.py
from utils.logging_config import get_logger
from embeddings.services import EmbeddingService, SparseService
from qdrant_client import QdrantClient, models
from dataclasses import dataclass
from config.settings import Settings

logger = get_logger(__name__)
cfg = Settings()

@dataclass
class RetrievalResult:
    """
    Represents a single retrieved legal chunk with all its metadata.

    Using a dataclass instead of a plain dictionary gives us:
    1. Dot notation access: result.heading (not result["heading"])
    2. Type hints on every field for IDE autocomplete and error catching
    3. Automatic __repr__ for clean printing during debugging
    4. Immutability option (frozen=True) if needed later

    Every field here corresponds to a piece of information the LLM
    or agent layer will need to construct a cited legal answer.
    """

    text: str
    source: str

    doc_key: str

    heading: str

    similarity: float

    chunk_type: str

    chunk_index: int

    document_category: str

    document_year: int

    authority: str

    is_continuation: bool = False

    chunk_id: str = ""

    def to_context_string(self) -> str:
        """
        Formats this result as a context block for LLM prompt injection.
        
        This is the string that will be inserted into the LLM's system
        prompt as retrieved context. The format is designed to:
        1. Clearly label the source so the LLM can cite it accurately
        2. Include the legal text verbatim so the LLM answers from evidence
        3. Be compact enough to fit multiple results in one prompt
        
        Returns:
            Formatted string ready for LLM context injection
        """

        return (
            f"[SOURCE: {self.source}]\n"
            f"[SECTION: {self.heading}]\n"
            f"[RELEVANCE: {self.similarity:.2f}]\n"
            f"{self.text}"
        )

    def to_citation(self) -> str:
            """
            Produces a short citation string for use in answers.
    
            e.g. "Section 9 of the Labour Act Cap L1 LFN 2004"
    
            Returns:
                Short citation string
            """
            return f"{self.heading} of the {self.source}"
    
    def to_dict(self) -> dict:
        """
        Converts the result to a plain dictionary.
    
        Useful when serialising results to JSON for logging,
        API responses, or passing to non-Python systems.
    
        Returns:
            Dictionary with all fields
        """
        return {
            "text": self.text,
            "source": self.source,
            "doc_key": self.doc_key,
            "heading": self.heading,
            "similarity": self.similarity,
            "chunk_type": self.chunk_type,
            "chunk_index": self.chunk_index,
            "document_category": self.document_category,
            "document_year": self.document_year,
            "authority": self.authority,
            "is_continuation": self.is_continuation,
            "chunk_id": self.chunk_id,
        }

class Retriever:
     def __inti__(
         self,
         client = cfg.vectorstore.client,
         collection_name = cfg.vectorstore.collection_name,
         embedding = EmbeddingService(),
         sparse = SparseService()
     ):
          """
          Initialises the retriever 
          """
          
          logger.info("Initialising Retriever...")
          # --- Validate vector store exists ---
          # We raise FileNotFoundError (not return None) because without
                      # the vector store, the retriever is completely non-functional.
                      # A loud crash with a clear message is better than silent failure.
    