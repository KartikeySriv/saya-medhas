"""Semantic embedding generation for document chunks."""

import logging
from typing import List

from sentence_transformers import SentenceTransformer

from app.core.config import settings
from app.models.document_chunk import DocumentChunk

logger = logging.getLogger(__name__)


class EmptyTextError(Exception):
    """Raised when text is empty or contains only whitespace."""

    pass


class EmbeddingGenerationError(Exception):
    """Raised when embedding generation fails."""

    pass


class EmbeddingService:
    """Generates semantic embeddings for document chunks.
    
    This service loads a SentenceTransformer model once and provides
    methods to generate embeddings for single chunks or batches of chunks.
    It only converts text to vectors and has no knowledge of databases,
    retrieval, or search functionality.
    """

    def __init__(self, model_name: str | None = None):
        """Initialize the embedding service and load the model.
        
        Args:
            model_name: Name of the SentenceTransformer model to use.
                If None, uses the model from settings.EMBEDDING_MODEL.
                
        Raises:
            EmbeddingGenerationError: If model loading fails.
        """
        self.model_name = model_name or settings.EMBEDDING_MODEL
        logger.info("Loading embedding model...")
        
        try:
            self.model = SentenceTransformer(self.model_name)
            logger.info("Embedding model loaded.")
        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            raise EmbeddingGenerationError(f"Failed to load model '{self.model_name}': {e}")

    def generate_embedding(self, text: str) -> List[float]:
        """Generate an embedding for a single text string.
        
        Args:
            text: Text to generate embedding for.
            
        Returns:
            List of float values representing the embedding vector.
            
        Raises:
            EmptyTextError: If text is empty or contains only whitespace.
            EmbeddingGenerationError: If embedding generation fails.
        """
        if not text or not text.strip():
            raise EmptyTextError("Cannot generate embedding for empty or whitespace-only text")

        try:
            embedding = self.model.encode(text, convert_to_numpy=True)
            return embedding.tolist()
        except Exception as e:
            logger.error(f"Failed to generate embedding: {e}")
            raise EmbeddingGenerationError(f"Embedding generation failed: {e}")

    def embed_chunk(self, chunk: DocumentChunk) -> DocumentChunk:
        """Generate embedding for a single document chunk.
        
        Populates the chunk.embedding field with the generated vector.
        All other fields remain unchanged.
        
        Args:
            chunk: DocumentChunk to embed.
            
        Returns:
            The same DocumentChunk with embedding field populated.
            
        Raises:
            EmptyTextError: If chunk text is empty or whitespace-only.
            EmbeddingGenerationError: If embedding generation fails.
        """
        embedding = self.generate_embedding(chunk.chunk_text)
        chunk.embedding = embedding
        logger.debug(f"Embedded chunk {chunk.chunk_id}")
        return chunk

    def embed_chunks(self, chunks: List[DocumentChunk]) -> List[DocumentChunk]:
        """Generate embeddings for a batch of document chunks.
        
        Uses batch processing for efficiency. Populates the embedding
        field for each chunk. All other fields remain unchanged.
        
        Args:
            chunks: List of DocumentChunk objects to embed.
            
        Returns:
            List of DocumentChunk objects with embeddings populated.
            
        Raises:
            EmptyTextError: If any chunk text is empty or whitespace-only.
            EmbeddingGenerationError: If embedding generation fails.
        """
        if not chunks:
            logger.info("No chunks to embed.")
            return []

        logger.info("Generating embeddings...")

        # Validate all texts before batch processing
        texts = []
        for chunk in chunks:
            if not chunk.chunk_text or not chunk.chunk_text.strip():
                raise EmptyTextError(
                    f"Cannot generate embedding for chunk {chunk.chunk_id}: "
                    "empty or whitespace-only text"
                )
            texts.append(chunk.chunk_text)

        try:
            # Batch encode all texts at once
            embeddings = self.model.encode(texts, convert_to_numpy=True)
            
            # Populate embeddings back into chunks
            for chunk, embedding in zip(chunks, embeddings):
                chunk.embedding = embedding.tolist()
                logger.debug(f"Embedded chunk {chunk.chunk_id}")

            logger.info(f"Embedded {len(chunks)} chunks successfully.")
            return chunks

        except Exception as e:
            logger.error(f"Failed to generate batch embeddings: {e}")
            raise EmbeddingGenerationError(f"Batch embedding generation failed: {e}")
