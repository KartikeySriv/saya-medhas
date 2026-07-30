"""Pydantic model for semantic search results."""

from pydantic import BaseModel, Field
from typing import Optional


class SearchResult(BaseModel):
    """Model representing a single search result from semantic retrieval."""
    
    chunk_id: str = Field(..., description="Unique identifier for the chunk")
    document_id: str = Field(..., description="Document ID the chunk belongs to")
    section_title: str = Field(..., description="Title of the section")
    chunk_text: str = Field(..., description="Text content of the chunk")
    similarity_score: float = Field(..., description="Cosine similarity score (0-1, higher is better)")
    rank: Optional[int] = Field(None, description="Rank of the result in the search results")
    
    # Document metadata
    document_title: Optional[str] = Field(None, description="Title of the document")
    document_source_type: Optional[str] = Field(None, description="Source type of the document")
    document_customer_scope: Optional[str] = Field(None, description="Customer scope of the document")
    document_sensitivity: Optional[str] = Field(None, description="Sensitivity level of the document")
    document_classification: Optional[str] = Field(None, description="Classification of the document")
    
    class Config:
        """Pydantic configuration."""
        json_schema_extra = {
            "example": {
                "chunk_id": "PLT-001-0",
                "document_id": "PLT-001",
                "section_title": "Introduction",
                "chunk_text": "Kavach OS is a secure platform...",
                "similarity_score": 0.85,
                "rank": 1,
                "document_title": "Kavach OS Platform Overview",
                "document_source_type": "PLATFORM",
                "document_customer_scope": "SHARED",
                "document_sensitivity": "PUBLIC",
                "document_classification": "REFERENCE"
            }
        }
