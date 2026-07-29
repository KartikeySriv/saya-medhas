"""Repository for persisting documents and chunks to PostgreSQL with pgvector."""

import json
import logging
from typing import List, Optional

from sqlalchemy.orm import Session

from app.database.models import DocumentORM, ChunkORM
from app.models.document_chunk import DocumentChunk
from app.models.parsed_document import ParsedDocument

logger = logging.getLogger(__name__)


class EnterpriseKnowledgeRepository:
    """Repository for storing and retrieving enterprise knowledge base data.
    
    This repository handles persistence of documents and their chunks to PostgreSQL
    with pgvector support. It does not implement search or retrieval functionality - only storage.
    """

    def __init__(self, db: Session):
        """Initialize repository with database session.
        
        Args:
            db: SQLAlchemy database session.
        """
        self.db = db

    def save_document(self, document: ParsedDocument, file_path: str) -> DocumentORM:
        """Save a document to the database.
        
        Args:
            document: ParsedDocument to save.
            file_path: Original file path of the document.
            
        Returns:
            Created DocumentORM instance.
        """
        logger.info(f"Saving document {document.metadata.document_id}")

        document_orm = DocumentORM(
            document_id=document.metadata.document_id,
            title=document.metadata.title,
            source_type=document.metadata.source_type,
            customer_scope=document.metadata.customer_scope,
            classification=document.metadata.classification,
            sensitivity=document.metadata.sensitivity,
            allowed_roles=json.dumps(document.metadata.allowed_roles),
            related_documents=json.dumps(document.metadata.related_documents),
            file_path=file_path,
        )

        self.db.add(document_orm)
        self.db.commit()
        self.db.refresh(document_orm)

        logger.info(f"Saved document {document.metadata.document_id}")
        return document_orm

    def save_chunk(self, chunk: DocumentChunk) -> ChunkORM:
        """Save a chunk to the database.
        
        Args:
            chunk: DocumentChunk to save.
            
        Returns:
            Created ChunkORM instance.
        """
        # Embedding is stored directly as Vector(384) - NO JSON serialization
        chunk_orm = ChunkORM(
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            chunk_index=chunk.chunk_index,
            section_title=chunk.section_title,
            heading_level=chunk.heading_level,
            chunk_text=chunk.chunk_text,
            token_count=chunk.token_count,
            embedding=chunk.embedding,  # Direct assignment to Vector(384)
        )

        self.db.add(chunk_orm)
        self.db.commit()
        self.db.refresh(chunk_orm)

        return chunk_orm

    def save_document_with_chunks(
        self, document: ParsedDocument, chunks: List[DocumentChunk], file_path: str
    ) -> DocumentORM:
        """Save a document and all its chunks in a single transaction.
        
        Args:
            document: ParsedDocument to save.
            chunks: List of DocumentChunk objects to save.
            file_path: Original file path of the document.
            
        Returns:
            Created DocumentORM instance with associated chunks.
        """
        logger.info(f"Saving document {document.metadata.document_id} with {len(chunks)} chunks")

        # Create document ORM instance
        document_orm = DocumentORM(
            document_id=document.metadata.document_id,
            title=document.metadata.title,
            source_type=document.metadata.source_type,
            customer_scope=document.metadata.customer_scope,
            classification=document.metadata.classification,
            sensitivity=document.metadata.sensitivity,
            allowed_roles=json.dumps(document.metadata.allowed_roles),
            related_documents=json.dumps(document.metadata.related_documents),
            file_path=file_path,
        )

        # Add document to session
        self.db.add(document_orm)

        # Create and add all chunks to session
        for chunk in chunks:
            chunk_orm = ChunkORM(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                chunk_index=chunk.chunk_index,
                section_title=chunk.section_title,
                heading_level=chunk.heading_level,
                chunk_text=chunk.chunk_text,
                token_count=chunk.token_count,
                embedding=chunk.embedding,  # Direct assignment to Vector(384)
            )
            self.db.add(chunk_orm)

        # Single commit for all operations
        self.db.commit()
        self.db.refresh(document_orm)

        logger.info(f"Saved document {document.metadata.document_id} with {len(chunks)} chunks")
        return document_orm

    def get_document(self, document_id: str) -> Optional[DocumentORM]:
        """Retrieve a document by ID.
        
        Args:
            document_id: Document ID to retrieve.
            
        Returns:
            DocumentORM instance if found, None otherwise.
        """
        return self.db.query(DocumentORM).filter(DocumentORM.document_id == document_id).first()

    def count_documents(self) -> int:
        """Count total number of documents in the database.
        
        Returns:
            Number of documents.
        """
        return self.db.query(DocumentORM).count()

    def count_chunks(self) -> int:
        """Count total number of chunks in the database.
        
        Returns:
            Number of chunks.
        """
        return self.db.query(ChunkORM).count()
