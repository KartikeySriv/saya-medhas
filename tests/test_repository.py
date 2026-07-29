"""Unit tests for EnterpriseKnowledgeRepository with PostgreSQL + pgvector."""

import json
import pytest

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database.database import Base, create_tables
from app.database.models import DocumentORM, ChunkORM
from app.database.repository import EnterpriseKnowledgeRepository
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
    session.query(ChunkORM).filter(ChunkORM.chunk_id.like("TEST-%")).delete()
    session.query(DocumentORM).filter(DocumentORM.document_id.like("TEST-%")).delete()
    session.commit()
    
    yield session
    session.rollback()
    session.close()


@pytest.fixture
def repository(session):
    """Create repository instance with test session."""
    return EnterpriseKnowledgeRepository(session)


class TestEnterpriseKnowledgeRepository:
    """Test suite for EnterpriseKnowledgeRepository with PostgreSQL + pgvector."""

    def test_save_document(self, repository):
        """Test saving a document to PostgreSQL."""
        metadata = DocumentMetadata(
            document_id="TEST-001",
            title="Test Document",
            source_type="PLATFORM",
            customer_scope="SHARED",
            sensitivity="PUBLIC",
            classification="REFERENCE",
            allowed_roles=["ADMIN"],
            related_documents=["DOC-002"],
        )

        document = ParsedDocument(metadata=metadata, body="Test body content.")

        document_orm = repository.save_document(document, "test/path.adoc")

        assert document_orm.document_id == "TEST-001"
        assert document_orm.title == "Test Document"
        assert document_orm.source_type == "PLATFORM"
        assert document_orm.customer_scope == "SHARED"
        assert document_orm.sensitivity == "PUBLIC"
        assert document_orm.classification == "REFERENCE"
        assert json.loads(document_orm.allowed_roles) == ["ADMIN"]
        assert json.loads(document_orm.related_documents) == ["DOC-002"]
        assert document_orm.file_path == "test/path.adoc"

    def test_save_chunk(self, repository):
        """Test saving a chunk with Vector(384) embedding."""
        # First save a document to establish foreign key
        metadata = DocumentMetadata(
            document_id="TEST-001",
            title="Test",
            source_type="PLATFORM",
            customer_scope="SHARED",
            sensitivity="PUBLIC",
            classification="REFERENCE",
        )
        document = ParsedDocument(metadata=metadata, body="Body")
        repository.save_document(document, "test/path.adoc")

        # Now save a chunk with Vector(384) embedding
        chunk = DocumentChunk(
            chunk_id="TEST-001-0",
            document_id="TEST-001",
            chunk_index=0,
            section_title="Section 1",
            heading_level=2,
            chunk_text="Chunk content",
            token_count=2,
            metadata=metadata,
            embedding=[0.1] * 384,  # Vector(384) - NOT JSON
        )

        chunk_orm = repository.save_chunk(chunk)

        assert chunk_orm.chunk_id == "TEST-001-0"
        assert chunk_orm.document_id == "TEST-001"
        assert chunk_orm.chunk_index == 0
        assert chunk_orm.section_title == "Section 1"
        assert chunk_orm.heading_level == 2
        assert chunk_orm.chunk_text == "Chunk content"
        assert chunk_orm.token_count == 2
        # Embedding is stored as Vector(384) - verify it's a list
        assert isinstance(chunk_orm.embedding, list)
        assert len(chunk_orm.embedding) == 384

    def test_save_document_with_chunks(self, repository):
        """Test saving a document with multiple chunks."""
        metadata = DocumentMetadata(
            document_id="TEST-001",
            title="Test",
            source_type="PLATFORM",
            customer_scope="SHARED",
            sensitivity="PUBLIC",
            classification="REFERENCE",
        )

        document = ParsedDocument(metadata=metadata, body="Body")

        chunks = [
            DocumentChunk(
                chunk_id="TEST-001-0",
                document_id="TEST-001",
                chunk_index=0,
                section_title="Section 1",
                heading_level=2,
                chunk_text="Content 1",
                token_count=2,
                metadata=metadata,
                embedding=[0.1] * 384,
            ),
            DocumentChunk(
                chunk_id="TEST-001-1",
                document_id="TEST-001",
                chunk_index=1,
                section_title="Section 2",
                heading_level=2,
                chunk_text="Content 2",
                token_count=2,
                metadata=metadata,
                embedding=[0.2] * 384,
            ),
        ]

        document_orm = repository.save_document_with_chunks(document, chunks, "test/path.adoc")

        assert document_orm.document_id == "TEST-001"
        # Count only TEST-* records to isolate from production data
        assert repository.db.query(DocumentORM).filter(DocumentORM.document_id.like("TEST-%")).count() == 1
        assert repository.db.query(ChunkORM).filter(ChunkORM.chunk_id.like("TEST-%")).count() == 2

    def test_get_document(self, repository):
        """Test retrieving a document by ID."""
        metadata = DocumentMetadata(
            document_id="TEST-001",
            title="Test",
            source_type="PLATFORM",
            customer_scope="SHARED",
            sensitivity="PUBLIC",
            classification="REFERENCE",
        )

        document = ParsedDocument(metadata=metadata, body="Body")
        repository.save_document(document, "test/path.adoc")

        retrieved = repository.get_document("TEST-001")

        assert retrieved is not None
        assert retrieved.document_id == "TEST-001"
        assert retrieved.title == "Test"

    def test_get_document_not_found(self, repository):
        """Test retrieving a non-existent document."""
        retrieved = repository.get_document("NONEXISTENT")
        assert retrieved is None

    def test_count_documents(self, repository):
        """Test counting documents."""
        # Save multiple documents
        for i in range(3):
            metadata = DocumentMetadata(
                document_id=f"TEST-{i:03d}",
                title=f"Test {i}",
                source_type="PLATFORM",
                customer_scope="SHARED",
                sensitivity="PUBLIC",
                classification="REFERENCE",
            )
            document = ParsedDocument(metadata=metadata, body="Body")
            repository.save_document(document, f"test/path{i}.adoc")

        # Count only TEST-* records to isolate from production data
        assert repository.db.query(DocumentORM).filter(DocumentORM.document_id.like("TEST-%")).count() == 3

    def test_count_chunks(self, repository):
        """Test counting chunks."""
        # Save document and chunks
        metadata = DocumentMetadata(
            document_id="TEST-001",
            title="Test",
            source_type="PLATFORM",
            customer_scope="SHARED",
            sensitivity="PUBLIC",
            classification="REFERENCE",
        )
        document = ParsedDocument(metadata=metadata, body="Body")
        repository.save_document(document, "test/path.adoc")

        for i in range(5):
            chunk = DocumentChunk(
                chunk_id=f"TEST-001-{i}",
                document_id="TEST-001",
                chunk_index=i,
                section_title=f"Section {i}",
                heading_level=2,
                chunk_text=f"Content {i}",
                token_count=2,
                metadata=metadata,
                embedding=[0.1] * 384,
            )
            repository.save_chunk(chunk)

        # Count only TEST-* records to isolate from production data
        assert repository.db.query(ChunkORM).filter(ChunkORM.chunk_id.like("TEST-%")).count() == 5

    def test_foreign_key_relationship(self, repository):
        """Test that chunks are properly linked to documents via foreign key."""
        metadata = DocumentMetadata(
            document_id="TEST-001",
            title="Test",
            source_type="PLATFORM",
            customer_scope="SHARED",
            sensitivity="PUBLIC",
            classification="REFERENCE",
        )

        document = ParsedDocument(metadata=metadata, body="Body")
        document_orm = repository.save_document(document, "test/path.adoc")

        chunk = DocumentChunk(
            chunk_id="TEST-001-0",
            document_id="TEST-001",
            chunk_index=0,
            section_title="Section 1",
            heading_level=2,
            chunk_text="Content",
            token_count=1,
            metadata=metadata,
            embedding=[0.1] * 384,
        )
        repository.save_chunk(chunk)

        # Retrieve document and check relationship
        retrieved_doc = repository.get_document("TEST-001")
        assert len(retrieved_doc.chunks) == 1
        assert retrieved_doc.chunks[0].chunk_id == "TEST-001-0"
