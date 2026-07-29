"""Enterprise AsciiDoc parser for extracting metadata and document body."""

import logging
from pathlib import Path
from typing import Dict

from app.models.document_metadata import DocumentMetadata
from app.models.parsed_document import ParsedDocument

logger = logging.getLogger(__name__)


class MissingRequiredMetadataError(Exception):
    """Raised when a required metadata field is missing from the document."""

    pass


class InvalidMetadataFormatError(Exception):
    """Raised when metadata has an invalid format."""

    pass


class AsciiDocParser:
    """Parses enterprise AsciiDoc documents into metadata and body.
    
    This parser extracts the metadata header section (lines starting with :)
    and separates it from the document body. It validates required fields
    and converts comma-separated values into lists.
    
    The parser is completely independent from chunking, embeddings, and
    database operations - it only parses a single document.
    """

    # Required metadata fields that must be present in every document
    REQUIRED_FIELDS = {
        "doc-id",
        "title",
        "source-type",
        "customer-scope",
        "sensitivity",
        "classification",
    }

    # Mapping from AsciiDoc attribute names to model field names
    FIELD_MAPPING = {
        "doc-id": "document_id",
        "source-type": "source_type",
        "customer-scope": "customer_scope",
        "allowed-roles": "allowed_roles",
        "related-documents": "related_documents",
    }

    def parse(self, file_path: Path) -> ParsedDocument:
        """Parse a single AsciiDoc file into metadata and body.
        
        Args:
            file_path: Path to the .adoc file to parse.
            
        Returns:
            ParsedDocument containing the extracted metadata and body.
            
        Raises:
            FileNotFoundError: If the file does not exist.
            MissingRequiredMetadataError: If required metadata fields are missing.
            InvalidMetadataFormatError: If metadata format is invalid.
        """
        logger.debug(f"Parsing document: {file_path}")

        if not file_path.exists():
            raise FileNotFoundError(f"Document file does not exist: {file_path}")

        # Read file content
        content = file_path.read_text(encoding="utf-8")
        lines = content.splitlines()

        # Extract metadata and body
        metadata_dict, body_start_index = self._extract_metadata(lines)
        body = self._extract_body(lines, body_start_index)

        # Validate required fields
        self._validate_required_fields(metadata_dict)

        # Build DocumentMetadata
        document_metadata = self._build_metadata(metadata_dict)

        logger.debug(f"Successfully parsed document: {document_metadata.document_id}")

        return ParsedDocument(metadata=document_metadata, body=body)

    def _extract_metadata(self, lines: list[str]) -> tuple[Dict[str, str], int]:
        """Extract metadata lines from the document header.
        
        Args:
            lines: List of document lines.
            
        Returns:
            Tuple of (metadata_dict, body_start_index).
            metadata_dict maps attribute names to their values.
            body_start_index is the line number where the body begins.
        """
        metadata_dict: Dict[str, str] = {}
        body_start_index = len(lines)  # Default to end of file (no body)
        in_metadata_section = False

        for i, line in enumerate(lines):
            stripped = line.strip()
            
            # Extract title from AsciiDoc heading line (starts with =)
            if stripped.startswith("=") and not stripped.startswith("=="):
                # This is a level 1 heading (= Title), extract as title
                title = stripped.lstrip("=").strip()
                if title:
                    metadata_dict["title"] = title
                continue
            
            # Skip other heading lines (==, ===)
            if stripped.startswith("="):
                continue
            
            # Empty line before metadata section - skip
            if not stripped and not in_metadata_section:
                continue
            
            if stripped.startswith(":"):
                # We're now in the metadata section
                in_metadata_section = True
                
                # Parse metadata line (e.g., ":doc-id: COMP-001")
                if ":" in line[1:]:
                    key, _, value = line[1:].partition(":")
                    key = key.strip()
                    value = value.strip()
                    
                    # Only store non-empty values
                    if value:
                        metadata_dict[key] = value
                else:
                    # Invalid format - line starts with : but has no value
                    logger.warning(f"Skipping invalid metadata line: {line}")
            elif stripped == "" and in_metadata_section:
                # Empty line after metadata marks end of metadata section
                body_start_index = i + 1
                break
            elif stripped and in_metadata_section:
                # First non-empty, non-metadata line after metadata section
                body_start_index = i
                break
            elif stripped:
                # Non-empty line before metadata section - start of body
                body_start_index = i
                break

        return metadata_dict, body_start_index

    def _extract_body(self, lines: list[str], start_index: int) -> str:
        """Extract the document body from the given start index.
        
        Args:
            lines: List of document lines.
            start_index: Line index where the body begins.
            
        Returns:
            The document body as a string, preserving original formatting.
        """
        if start_index >= len(lines):
            return ""
        
        # Join lines with newlines to preserve original formatting
        body = "\n".join(lines[start_index:])
        return body

    def _validate_required_fields(self, metadata_dict: Dict[str, str]) -> None:
        """Validate that all required metadata fields are present.
        
        Args:
            metadata_dict: Dictionary of extracted metadata.
            
        Raises:
            MissingRequiredMetadataError: If any required field is missing.
        """
        missing_fields = self.REQUIRED_FIELDS - set(metadata_dict.keys())
        
        if missing_fields:
            raise MissingRequiredMetadataError(
                f"Missing required metadata fields: {', '.join(sorted(missing_fields))}"
            )

    def _build_metadata(self, metadata_dict: Dict[str, str]) -> DocumentMetadata:
        """Build a DocumentMetadata object from the extracted metadata.
        
        Args:
            metadata_dict: Dictionary of extracted metadata.
            
        Returns:
            DocumentMetadata instance.
        """
        # Map AsciiDoc attribute names to model field names
        mapped_data = {}
        for adoc_key, value in metadata_dict.items():
            model_key = self.FIELD_MAPPING.get(adoc_key, adoc_key)
            mapped_data[model_key] = value

        try:
            return DocumentMetadata(**mapped_data)
        except Exception as e:
            raise InvalidMetadataFormatError(
                f"Failed to build DocumentMetadata: {e}"
            )
