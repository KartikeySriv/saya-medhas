"""Document metadata models for enterprise AsciiDoc documents."""

from typing import List
from pydantic import BaseModel, field_validator


class DocumentMetadata(BaseModel):
    """Metadata extracted from enterprise AsciiDoc documents.
    
    All fields are extracted from the document header section which
    uses AsciiDoc attribute syntax (e.g., :doc-id: COMP-001).
    """

    document_id: str
    title: str
    source_type: str
    customer_scope: str
    sensitivity: str
    classification: str
    allowed_roles: List[str] = []
    related_documents: List[str] = []

    @field_validator("allowed_roles", "related_documents", mode="before")
    @classmethod
    def parse_comma_separated_list(cls, value) -> List[str]:
        """Parse comma-separated string into a list of stripped strings.
        
        Args:
            value: Either a comma-separated string, a list, or an empty value.
            
        Returns:
            List of non-empty stripped strings.
        """
        if not value:
            return []
        
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
        
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        
        return []
