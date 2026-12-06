# src/retriever/reranker
from src.utils.logging_config import get_logger
from abc import ABC, abstractmethod
from src.embeddings.loader import get_reranker_model

logger = get_logger(__name__)

class Reranker(ABC):
    @abstractmethod
    def rerank(self, query: str, docs: list, top_n: int) -> list[tuple[str, float]]:
        pass

class MiniLMranker:
    def __init__(self):
        self.model = get_reranker_model()

    def create_pairs(self, retrieved_docs: list, query: str) -> tuple[list]:
        """
        Create pairs of (query, document) for reranking.
        Args:
            retrieved_docs: List of retrieved documents
            query: user prompt
        
        Returns:
            List of tuples containing (query, document)
        """
        if not retrieved_docs or len(retrieved_docs) < 2:
            raise ValueError("retrieved_docs must contain at least two elements: results and query")
        try:
            logger.info("Creating pairs for reranking...")
            results = retrieved_docs
            pairs = [(query, doc.text) for doc in results]
            
            payloads = []
            for i, j in enumerate(results):
                payloads.append(results[i].payload)

        except Exception as e:
            logger.error(f"Failed to create pairs for reranking due to {e}")
            raise
        return pairs, payloads
    
    def rerank(
            self, query: str, 
            pairs: list, 
            top_n: int,
            payloads
            ) -> list[tuple[str, float]]:

        if not pairs:
            raise ValueError("Documents must be non-empty")

        try:
            logger.info(f"Reranking {len(payloads)} retrieved results...")
            scores = self.model.predict(pairs)
            for doc, score in zip(payloads, scores):
                doc["rerank_score"] = float(score)

            reranked_results = sorted(
                payloads, key=lambda x: x["rerank_score"], reverse=True
                )

            logger.info(f"query: {query}")
            logger.info(f"Top Score: {reranked_results[0]['rerank_score']:.4f}")
            logger.info(f"Section: {reranked_results[0]['section']} - {reranked_results[0]['section_title']}")

        except Exception as e:
            logger.error(f"Failed to reranker retrived docs due to {e}")
            raise

        return reranked_results[ :top_n]
