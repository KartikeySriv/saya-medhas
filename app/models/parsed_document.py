"""Parsed document models for enterprise AsciiDoc documents."""

from pydantic import BaseModel

from app.models.document_metadata import DocumentMetadata


class ParsedDocument(BaseModel):
    """A parsed AsciiDoc document with separated metadata and body.
    
    This model represents the result of parsing a single AsciiDoc file,
    where the metadata header has been extracted into a DocumentMetadata
    instance and the document body is preserved as raw text.
    """

    metadata: DocumentMetadata
    body: str
