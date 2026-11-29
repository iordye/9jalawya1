# src/retrieval/retriever.py
import time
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

    score: float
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
    def __init__(
        self,
        client=None,
        collection_name: str | None = None,
        embedding: EmbeddingService | None = None,
        sparse: SparseService | None = None,
    ):
        """
        Initialises the retriever.
        """
        logger.info("Initialising Retriever...")

        # Resolve defaults here, at call time, not in the signature
        self.client = client or cfg.vectorstore.client
        self.collection_name = collection_name or cfg.vectorstore.collection_name
        self.embedding = embedding or EmbeddingService()
        self.sparse = sparse or SparseService()

        # --- Validate vector store exists ---
        # We raise FileNotFoundError (not return None) because without
        # the vector store, the retriever is completely non-functional.
        # A loud crash with a clear message is better than silent failure.
        try:
            exists = self.client.collection_exists(self.collection_name)
        except Exception as e:
            logger.exception("Could not reach Qdrant")
            raise ConnectionError(
                "Could not connect to Qdrant. Is the container running "
                "(docker compose up -d) and is the URL correct?"
            ) from e

        if not exists:
            msg = (
                f"Qdrant collection '{self.collection_name}' does not exist. "
                "Run the ingestion pipeline first."
            )
            logger.error(msg)
            raise FileNotFoundError(msg)

        # An existing but empty collection is just as unusable
        n_points = self.client.count(self.collection_name, exact=True).count
        if n_points == 0:
            msg = f"Qdrant collection '{self.collection_name}' is empty. Run ingestion."
            logger.error(msg)
            raise FileNotFoundError(msg)

        # Check the collection has the vectors this retriever queries
        params = self.client.get_collection(self.collection_name).config.params
        dense_cfg = (params.vectors or {}) if isinstance(params.vectors, dict) else {}
        sparse_cfg = params.sparse_vectors or {}

        if "dense" not in dense_cfg or "sparse" not in sparse_cfg:
            raise ValueError(
                f"Collection '{self.collection_name}' must define a 'dense' vector and a "
                f"'sparse' vector. Found dense={list(dense_cfg)}, sparse={list(sparse_cfg)}."
            )

        # Guard against querying with a different embedding model than ingestion used
        model_dim = self.embedding.model.get_sentence_embedding_dimension()
        if dense_cfg["dense"].size != model_dim:
            raise ValueError(
                f"Embedding dimension mismatch: collection has {dense_cfg['dense'].size}, "
                f"model produces {model_dim}."
            )

        logger.info(
            "Retriever ready: collection='%s', points=%d", self.collection_name, n_points
        )

    import time
from dataclasses import dataclass, field

from qdrant_client import models


@dataclass
class RetrievedChunk:
    id: str
    score: float                    # fused (RRF) score: for ranking only, not thresholding
    doc_key: str
    section: int | None
    section_title: str | None
    text: str
    payload: dict = field(default_factory=dict)


class Retriever:
    # __init__ as before ...

    def retrieve(
        self,
        query: str,
        doc_keys: list[str] | None = None,
        k: int = 20,
    ) -> list[RetrievedChunk]:
        if not query or not query.strip():
            logger.warning("Empty query received; returning no results.")
            return []
        if k < 1:
            raise ValueError("k must be at least 1")

        query = query.strip()
        start = time.perf_counter()
        logger.info("Query: '%s%s'", query[:80], "..." if len(query) > 80 else "")

        # Build the filter. No try/except: a bug here should fail loudly,
        # never fall back to an unfiltered search.
        flt = None
        if doc_keys:
            logger.info("Filtering retrieval by doc_keys=%s", doc_keys)
            flt = models.Filter(
                must=[models.FieldCondition(key="doc_key", match=models.MatchAny(any=doc_keys))]
            )

        try:
            dense_q = self.embedding.embed_query(query)
            sp = self.sparse.embed_query(query)
            sparse_q = models.SparseVector(
                indices=sp.indices.tolist(), values=sp.values.tolist()
            )

            res = self.client.query_points(
                collection_name=self.collection_name,
                prefetch=[
                    models.Prefetch(query=dense_q, using="dense", limit=k, filter=flt),
                    models.Prefetch(query=sparse_q, using="sparse", limit=k, filter=flt),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=k,
                with_payload=True,
            )
        except Exception:
            logger.exception("Retrieval failed (query='%s', doc_keys=%s)", query[:80], doc_keys)
            raise

        chunks = [
            RetrievedChunk(
                id=str(p.id),
                score=p.score,
                doc_key=p.payload.get("doc_key"),
                section=p.payload.get("section"),
                section_title=p.payload.get("section_title"),
                text=p.payload.get("text", ""),
                payload=p.payload,
            )
            for p in res.points
        ]

        logger.info(
            "Retrieved %d chunks in %.3fs (top fused score: %s)",
            len(chunks),
            time.perf_counter() - start,
            f"{chunks[0].score:.4f}" if chunks else "n/a",
        )
        return chunks


        
