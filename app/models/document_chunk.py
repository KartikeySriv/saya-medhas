"""Document chunk models for structure-aware semantic chunking."""

from typing import List, Optional

from pydantic import BaseModel

from app.models.document_metadata import DocumentMetadata


class DocumentChunk(BaseModel):
    """A chunk of a document created by structure-aware semantic chunking.
    
    Each chunk preserves the section hierarchy and inherits all metadata
    from its parent document. This enables future role-based access control
    and policy-aware retrieval at the chunk level.
    """

    chunk_id: str
    document_id: str
    chunk_index: int
    section_title: str
    heading_level: int
    chunk_text: str
    token_count: int
    metadata: DocumentMetadata
    embedding: Optional[List[float]] = None
