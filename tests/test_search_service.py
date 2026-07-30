"""Unit tests for SemanticSearchService."""

import pytest

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database.database import Base, create_tables
from app.database.models import DocumentORM, ChunkORM
from app.database.repository import EnterpriseKnowledgeRepository
from app.embeddings.embedding_service import EmbeddingService
from app.retrieval.search_service import SemanticSearchService, EmptyQueryError, InvalidTopKError
from app.models.document_chunk import DocumentChunk
from app.models.document_metadata import DocumentMetadata
from app.models.parsed_document import ParsedDocument


# Use the actual PostgreSQL database for testing
TEST_DATABASE_URL = "postgresql+psycopg://postgres:postgres@localhost:5432/saya_medhas"


@pytest.fixture(scope="module")
def engine():
    """Create test database engine."""
    engine = create_engine(TEST_DATABASE_URL, echo=False)
    # Create tables for testing
    Base.metadata.create_all(bind=engine)
    yield engine
    # Cleanup: drop tables after tests
    Base.metadata.drop_all(bind=engine)


@pytest.fixture
def session(engine):
    """Create test database session."""
    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()
    
    # Clean up any existing test data before each test
    session.query(ChunkORM).filter(ChunkORM.chunk_id.like("SEARCH-%")).delete()
    session.query(DocumentORM).filter(DocumentORM.document_id.like("SEARCH-%")).delete()
    session.commit()
    
    yield session
    session.rollback()
    session.close()


@pytest.fixture
def repository(session):
    """Create repository instance with test session."""
    return EnterpriseKnowledgeRepository(session)


@pytest.fixture
def embedding_service():
    """Create embedding service instance."""
    return EmbeddingService()


@pytest.fixture
def search_service(session, embedding_service):
    """Create search service instance with test session."""
    return SemanticSearchService(session, embedding_service)


@pytest.fixture
def sample_document(repository):
    """Create a sample document with chunks for testing."""
    metadata = DocumentMetadata(
        document_id="SEARCH-001",
        title="Test Document for Search",
        source_type="PLATFORM",
        customer_scope="SHARED",
        sensitivity="PUBLIC",
        classification="REFERENCE",
    )

    document = ParsedDocument(metadata=metadata, body="Test body content.")

    chunks = [
        DocumentChunk(
            chunk_id="SEARCH-001-0",
            document_id="SEARCH-001",
            chunk_index=0,
            section_title="Introduction",
            heading_level=2,
            chunk_text="This document discusses approval workflows and reconciliation processes.",
            token_count=12,
            metadata=metadata,
            embedding=[0.1] * 384,
        ),
        DocumentChunk(
            chunk_id="SEARCH-001-1",
            document_id="SEARCH-001",
            chunk_index=1,
            section_title="Approval Workflow",
            heading_level=2,
            chunk_text="The approval threshold for Bank Alpha is $10,000.",
            token_count=10,
            metadata=metadata,
            embedding=[0.2] * 384,
        ),
        DocumentChunk(
            chunk_id="SEARCH-001-2",
            document_id="SEARCH-001",
            chunk_index=2,
            section_title="Reconciliation",
            heading_level=2,
            chunk_text="Daily reconciliation involves matching transactions and resolving discrepancies.",
            token_count=11,
            metadata=metadata,
            embedding=[0.3] * 384,
        ),
    ]

    repository.save_document_with_chunks(document, chunks, "test/path.adoc")
    return metadata, chunks


class TestSemanticSearchService:
    """Test suite for SemanticSearchService."""

    def test_search_basic(self, search_service, sample_document):
        """Test basic semantic search functionality."""
        metadata, chunks = sample_document
        
        results = search_service.search("approval workflow", top_k=2)
        
        assert len(results) > 0
        assert all(isinstance(result.chunk_id, str) for result in results)
        assert all(isinstance(result.similarity_score, float) for result in results)
        assert all(0 <= result.similarity_score <= 1 for result in results)

    def test_search_ranking(self, search_service, sample_document):
        """Test that results are ranked by similarity score."""
        metadata, chunks = sample_document
        
        results = search_service.search("approval", top_k=3)
        
        # Results should be ranked by similarity score (descending)
        if len(results) > 1:
            for i in range(len(results) - 1):
                assert results[i].similarity_score >= results[i + 1].similarity_score

    def test_search_top_k(self, search_service, sample_document):
        """Test that top_k parameter limits results correctly."""
        metadata, chunks = sample_document
        
        results_3 = search_service.search("reconciliation", top_k=3)
        results_1 = search_service.search("reconciliation", top_k=1)
        
        assert len(results_3) <= 3
        assert len(results_1) <= 1

    def test_search_empty_query(self, search_service):
        """Test that empty query raises EmptyQueryError."""
        with pytest.raises(EmptyQueryError) as exc_info:
            search_service.search("")
        
        assert "Query cannot be empty" in str(exc_info.value)

    def test_search_whitespace_query(self, search_service):
        """Test that whitespace-only query raises EmptyQueryError."""
        with pytest.raises(EmptyQueryError) as exc_info:
            search_service.search("   ")
        
        assert "Query cannot be empty" in str(exc_info.value)

    def test_search_invalid_top_k_zero(self, search_service):
        """Test that top_k=0 raises InvalidTopKError."""
        with pytest.raises(InvalidTopKError) as exc_info:
            search_service.search("test", top_k=0)
        
        assert "top_k must be a positive integer" in str(exc_info.value)

    def test_search_invalid_top_k_negative(self, search_service):
        """Test that negative top_k raises InvalidTopKError."""
        with pytest.raises(InvalidTopKError) as exc_info:
            search_service.search("test", top_k=-1)
        
        assert "top_k must be a positive integer" in str(exc_info.value)

    def test_search_no_results(self, search_service, session):
        """Test search when no matching chunks exist."""
        # Clean up all test data to ensure no results
        session.query(ChunkORM).filter(ChunkORM.chunk_id.like("SEARCH-%")).delete()
        session.query(DocumentORM).filter(DocumentORM.document_id.like("SEARCH-%")).delete()
        session.commit()
        
        results = search_service.search("nonexistent query that should not match anything", top_k=5)
        
        # Should return empty list, not raise an error
        assert isinstance(results, list)
        assert len(results) == 0

    def test_search_result_fields(self, search_service, sample_document):
        """Test that search results contain all expected fields."""
        metadata, chunks = sample_document
        
        results = search_service.search("approval", top_k=1)
        
        if len(results) > 0:
            result = results[0]
            assert result.chunk_id is not None
            assert result.document_id is not None
            assert result.section_title is not None
            assert result.chunk_text is not None
            assert result.similarity_score is not None
            assert result.document_title is not None
            assert result.document_source_type is not None
            assert result.document_customer_scope is not None
            assert result.document_sensitivity is not None
            assert result.document_classification is not None

    def test_search_with_different_queries(self, search_service, sample_document):
        """Test search with various query types."""
        metadata, chunks = sample_document
        
        # Test different queries
        queries = [
            "approval threshold",
            "reconciliation process",
            "workflow configuration",
        ]
        
        for query in queries:
            results = search_service.search(query, top_k=2)
            assert isinstance(results, list)
            # Results may be empty if no matches, but should not raise errors
