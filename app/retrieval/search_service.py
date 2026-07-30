"""Semantic search service using pgvector for similarity search."""

import logging
from typing import List, Optional

from sqlalchemy.orm import Session
from sqlalchemy import cast, Float

from app.database.models import DocumentORM, ChunkORM
from app.embeddings.embedding_service import EmbeddingService
from app.models.search_result import SearchResult

logger = logging.getLogger(__name__)


class EmptyQueryError(Exception):
    """Raised when an empty query is provided for search."""
    pass


class InvalidTopKError(Exception):
    """Raised when an invalid top_k value is provided."""
    pass


class SemanticSearchService:
    """Service for semantic search using pgvector similarity search.
    
    This service generates embeddings for user queries and performs
    cosine similarity search against stored document chunks using
    PostgreSQL pgvector's <=> operator.
    """

    def __init__(self, db: Session, embedding_service: EmbeddingService):
        """Initialize the semantic search service.
        
        Args:
            db: SQLAlchemy database session.
            embedding_service: EmbeddingService for generating query embeddings.
        """
        self.db = db
        self.embedding_service = embedding_service

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> List[SearchResult]:
        """Perform semantic search for the given query.
        
        Args:
            query: User query text to search for.
            top_k: Number of top results to return (default: 5).
            
        Returns:
            List of SearchResult objects ranked by similarity score.
            
        Raises:
            EmptyQueryError: If query is empty or whitespace-only.
            InvalidTopKError: If top_k is not a positive integer.
        """
        # Validate inputs
        if not query or not query.strip():
            logger.warning("Empty query provided for search")
            raise EmptyQueryError("Query cannot be empty or whitespace-only")
        
        if top_k <= 0:
            logger.warning(f"Invalid top_k value: {top_k}")
            raise InvalidTopKError(f"top_k must be a positive integer, got {top_k}")
        
        logger.info(f"Performing semantic search for query: '{query}' (top_k={top_k})")
        
        # Generate embedding for the query
        logger.info("Generating query embedding...")
        query_embedding = self.embedding_service.generate_embedding(query)
        logger.info("Query embedding generated.")
        
        # Perform pgvector similarity search using cosine distance (<=>)
        # Note: pgvector <=> returns cosine distance, so we order by ascending distance
        # We'll use SQLAlchemy ORM with the pgvector operator and return the distance
        logger.info("Searching PostgreSQL using pgvector...")
        
        distance = cast(ChunkORM.embedding.op("<=>")(query_embedding), Float).label("distance")
        
        results = (
            self.db.query(
                ChunkORM.chunk_id,
                ChunkORM.document_id,
                ChunkORM.section_title,
                ChunkORM.chunk_text,
                distance,
                DocumentORM.title.label("document_title"),
                DocumentORM.source_type.label("document_source_type"),
                DocumentORM.customer_scope.label("document_customer_scope"),
                DocumentORM.sensitivity.label("document_sensitivity"),
                DocumentORM.classification.label("document_classification"),
            )
            .join(DocumentORM, ChunkORM.document_id == DocumentORM.document_id)
            .order_by(distance)
            .limit(top_k)
            .all()
        )
        
        logger.info(f"Retrieved {len(results)} matching chunks.")
        
        # Convert database results to SearchResult objects
        search_results = []
        for rank, result in enumerate(results, 1):
            # Convert cosine distance to similarity score
            # Cosine similarity = 1 - cosine distance
            similarity_score = 1.0 - float(result.distance)
            
            search_result = SearchResult(
                chunk_id=result.chunk_id,
                document_id=result.document_id,
                section_title=result.section_title,
                chunk_text=result.chunk_text,
                similarity_score=similarity_score,
                document_title=result.document_title,
                document_source_type=result.document_source_type,
                document_customer_scope=result.document_customer_scope,
                document_sensitivity=result.document_sensitivity,
                document_classification=result.document_classification,
                rank=rank,
            )
            search_results.append(search_result)
        
        logger.info("Semantic search completed successfully.")
        
        return search_results
