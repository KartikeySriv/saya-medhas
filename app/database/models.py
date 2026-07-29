"""SQLAlchemy ORM models for documents and chunks with pgvector support."""

import json
from typing import List

from sqlalchemy import String, Integer, ForeignKey, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship
from pgvector.sqlalchemy import Vector

from app.database.database import Base


class DocumentORM(Base):
    """ORM model for documents.
    
    Represents a single document from the knowledge base with its metadata.
    """
    
    __tablename__ = "documents"

    document_id: Mapped[str] = mapped_column(String, primary_key=True)
    title: Mapped[str] = mapped_column(String, nullable=False)
    source_type: Mapped[str] = mapped_column(String, nullable=False)
    customer_scope: Mapped[str] = mapped_column(String, nullable=False)
    classification: Mapped[str] = mapped_column(String, nullable=False)
    sensitivity: Mapped[str] = mapped_column(String, nullable=False)
    allowed_roles: Mapped[List[str]] = mapped_column(Text, nullable=False, default="[]")
    related_documents: Mapped[List[str]] = mapped_column(Text, nullable=False, default="[]")
    file_path: Mapped[str] = mapped_column(String, nullable=False)

    # Relationship to chunks
    chunks: Mapped[List["ChunkORM"]] = relationship(
        "ChunkORM", back_populates="document", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"<DocumentORM(document_id='{self.document_id}', title='{self.title}')>"


class ChunkORM(Base):
    """ORM model for document chunks with pgvector embedding.
    
    Represents a single chunk of a document with its embedding vector.
    References the parent document via foreign key.
    Embedding is stored as Vector(384) using pgvector.
    """
    
    __tablename__ = "chunks"

    chunk_id: Mapped[str] = mapped_column(String, primary_key=True)
    document_id: Mapped[str] = mapped_column(
        String, ForeignKey("documents.document_id"), nullable=False
    )
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    section_title: Mapped[str] = mapped_column(String, nullable=False)
    heading_level: Mapped[int] = mapped_column(Integer, nullable=False)
    chunk_text: Mapped[str] = mapped_column(Text, nullable=False)
    token_count: Mapped[int] = mapped_column(Integer, nullable=False)
    # pgvector Vector(384) for embeddings - NOT JSON, NOT TEXT
    embedding: Mapped[List[float]] = mapped_column(Vector(384), nullable=False)

    # Relationship to document
    document: Mapped["DocumentORM"] = relationship(
        "DocumentORM", back_populates="chunks"
    )

    def __repr__(self) -> str:
        return f"<ChunkORM(chunk_id='{self.chunk_id}', document_id='{self.document_id}')>"
