"""Unit tests for EmbeddingService."""

import pytest

from app.embeddings.embedding_service import (
    EmbeddingService,
    EmptyTextError,
    EmbeddingGenerationError,
)
from app.models.document_chunk import DocumentChunk
from app.models.document_metadata import DocumentMetadata


class TestEmbeddingService:
    """Test suite for EmbeddingService class."""

    def test_model_loading(self):
        """Test that EmbeddingService initializes correctly."""
        service = EmbeddingService()
        assert service.model is not None
        # SentenceTransformer normalizes model names, so check for the normalized version
        assert service.model_name in ["sentence-transformers/all-MiniLM-L6-v2", "all-MiniLM-L6-v2"]

    def test_single_embedding_generation(self):
        """Test generating embedding for a single text."""
        service = EmbeddingService()
        text = "This is a test sentence for embedding generation."
        
        embedding = service.generate_embedding(text)
        
        assert isinstance(embedding, list)
        assert len(embedding) == 384  # all-MiniLM-L6-v2 produces 384-dimensional embeddings
        assert all(isinstance(x, float) for x in embedding)

    def test_single_embedding_dimension(self):
        """Test that embedding dimension is exactly 384."""
        service = EmbeddingService()
        text = "Test text for dimension verification."
        
        embedding = service.generate_embedding(text)
        
        assert len(embedding) == 384

    def test_empty_string_raises_exception(self):
        """Test that empty string raises EmptyTextError."""
        service = EmbeddingService()
        
        with pytest.raises(EmptyTextError):
            service.generate_embedding("")

    def test_whitespace_only_raises_exception(self):
        """Test that whitespace-only text raises EmptyTextError."""
        service = EmbeddingService()
        
        with pytest.raises(EmptyTextError):
            service.generate_embedding("   ")

    def test_embed_chunk(self):
        """Test embedding a single DocumentChunk."""
        service = EmbeddingService()
        
        metadata = DocumentMetadata(
            document_id="TEST-001",
            title="Test",
            source_type="PLATFORM",
            customer_scope="SHARED",
            sensitivity="PUBLIC",
            classification="REFERENCE",
        )
        
        chunk = DocumentChunk(
            chunk_id="TEST-001-0",
            document_id="TEST-001",
            chunk_index=0,
            section_title="Test Section",
            heading_level=2,
            chunk_text="This is test content for the chunk.",
            token_count=10,
            metadata=metadata,
            embedding=None,
        )
        
        # Store original metadata for comparison
        original_document_id = chunk.document_id
        original_chunk_index = chunk.chunk_index
        original_heading_level = chunk.heading_level
        original_section_title = chunk.section_title
        original_token_count = chunk.token_count
        original_metadata = chunk.metadata
        
        embedded_chunk = service.embed_chunk(chunk)
        
        # Verify embedding was populated
        assert embedded_chunk.embedding is not None
        assert len(embedded_chunk.embedding) == 384
        
        # Verify metadata preservation
        assert embedded_chunk.document_id == original_document_id
        assert embedded_chunk.chunk_index == original_chunk_index
        assert embedded_chunk.heading_level == original_heading_level
        assert embedded_chunk.section_title == original_section_title
        assert embedded_chunk.token_count == original_token_count
        assert embedded_chunk.metadata == original_metadata

    def test_batch_embedding(self):
        """Test embedding multiple chunks in batch."""
        service = EmbeddingService()
        
        metadata = DocumentMetadata(
            document_id="TEST-001",
            title="Test",
            source_type="PLATFORM",
            customer_scope="SHARED",
            sensitivity="PUBLIC",
            classification="REFERENCE",
        )
        
        chunks = [
            DocumentChunk(
                chunk_id="TEST-001-0",
                document_id="TEST-001",
                chunk_index=0,
                section_title="Section 1",
                heading_level=2,
                chunk_text="Content for chunk 1.",
                token_count=5,
                metadata=metadata,
                embedding=None,
            ),
            DocumentChunk(
                chunk_id="TEST-001-1",
                document_id="TEST-001",
                chunk_index=1,
                section_title="Section 2",
                heading_level=2,
                chunk_text="Content for chunk 2.",
                token_count=5,
                metadata=metadata,
                embedding=None,
            ),
            DocumentChunk(
                chunk_id="TEST-001-2",
                document_id="TEST-001",
                chunk_index=2,
                section_title="Section 3",
                heading_level=2,
                chunk_text="Content for chunk 3.",
                token_count=5,
                metadata=metadata,
                embedding=None,
            ),
            DocumentChunk(
                chunk_id="TEST-001-3",
                document_id="TEST-001",
                chunk_index=3,
                section_title="Section 4",
                heading_level=2,
                chunk_text="Content for chunk 4.",
                token_count=5,
                metadata=metadata,
                embedding=None,
            ),
            DocumentChunk(
                chunk_id="TEST-001-4",
                document_id="TEST-001",
                chunk_index=4,
                section_title="Section 5",
                heading_level=2,
                chunk_text="Content for chunk 5.",
                token_count=5,
                metadata=metadata,
                embedding=None,
            ),
        ]
        
        embedded_chunks = service.embed_chunks(chunks)
        
        # Verify all chunks were embedded
        assert len(embedded_chunks) == 5
        
        # Verify all embeddings are populated
        for chunk in embedded_chunks:
            assert chunk.embedding is not None
            assert len(chunk.embedding) == 384

    def test_batch_empty_list(self):
        """Test batch embedding with empty list."""
        service = EmbeddingService()
        
        result = service.embed_chunks([])
        
        assert result == []

    def test_batch_with_empty_chunk_text_raises_exception(self):
        """Test that batch embedding with empty chunk text raises exception."""
        service = EmbeddingService()
        
        metadata = DocumentMetadata(
            document_id="TEST-001",
            title="Test",
            source_type="PLATFORM",
            customer_scope="SHARED",
            sensitivity="PUBLIC",
            classification="REFERENCE",
        )
        
        chunks = [
            DocumentChunk(
                chunk_id="TEST-001-0",
                document_id="TEST-001",
                chunk_index=0,
                section_title="Section 1",
                heading_level=2,
                chunk_text="Valid content.",
                token_count=2,
                metadata=metadata,
                embedding=None,
            ),
            DocumentChunk(
                chunk_id="TEST-001-1",
                document_id="TEST-001",
                chunk_index=1,
                section_title="Section 2",
                heading_level=2,
                chunk_text="",  # Empty text
                token_count=0,
                metadata=metadata,
                embedding=None,
            ),
        ]
        
        with pytest.raises(EmptyTextError):
            service.embed_chunks(chunks)

    def test_embedding_consistency(self):
        """Test that same input text produces same embedding dimension."""
        service = EmbeddingService()
        text = "Consistency test text."
        
        embedding1 = service.generate_embedding(text)
        embedding2 = service.generate_embedding(text)
        
        # Same text should produce same dimension
        assert len(embedding1) == len(embedding2) == 384
        
        # Same text should produce identical embeddings (deterministic)
        # Use approximate comparison for floating point
        for i in range(len(embedding1)):
            assert abs(embedding1[i] - embedding2[i]) < 1e-6

    def test_metadata_preservation_in_batch(self):
        """Test that metadata is preserved during batch embedding."""
        service = EmbeddingService()
        
        metadata = DocumentMetadata(
            document_id="TEST-001",
            title="Test",
            source_type="PLATFORM",
            customer_scope="SHARED",
            sensitivity="PUBLIC",
            classification="REFERENCE",
            allowed_roles=["ADMIN"],
            related_documents=["DOC-002"],
        )
        
        chunks = [
            DocumentChunk(
                chunk_id="TEST-001-0",
                document_id="TEST-001",
                chunk_index=0,
                section_title="Section 1",
                heading_level=2,
                chunk_text="Content 1.",
                token_count=2,
                metadata=metadata,
                embedding=None,
            ),
            DocumentChunk(
                chunk_id="TEST-001-1",
                document_id="TEST-001",
                chunk_index=1,
                section_title="Section 2",
                heading_level=3,
                chunk_text="Content 2.",
                token_count=2,
                metadata=metadata,
                embedding=None,
            ),
        ]
        
        # Store original values
        original_data = [
            {
                "document_id": c.document_id,
                "chunk_index": c.chunk_index,
                "heading_level": c.heading_level,
                "section_title": c.section_title,
                "token_count": c.token_count,
                "metadata": c.metadata,
            }
            for c in chunks
        ]
        
        embedded_chunks = service.embed_chunks(chunks)
        
        # Verify all metadata preserved
        for i, chunk in enumerate(embedded_chunks):
            assert chunk.document_id == original_data[i]["document_id"]
            assert chunk.chunk_index == original_data[i]["chunk_index"]
            assert chunk.heading_level == original_data[i]["heading_level"]
            assert chunk.section_title == original_data[i]["section_title"]
            assert chunk.token_count == original_data[i]["token_count"]
            assert chunk.metadata == original_data[i]["metadata"]
