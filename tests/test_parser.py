"""Unit tests for AsciiDocParser."""

import pytest
from pathlib import Path
import tempfile

from app.ingestion.parser import (
    AsciiDocParser,
    MissingRequiredMetadataError,
    InvalidMetadataFormatError,
)
from app.models.document_metadata import DocumentMetadata
from app.models.parsed_document import ParsedDocument


class TestAsciiDocParser:
    """Test suite for AsciiDocParser class."""

    def test_parse_valid_document(self):
        """Test parsing a valid AsciiDoc document with all metadata fields."""
        content = """= Test Document
:doc-id: TEST-001
:title: Test Title
:source-type: PLATFORM
:customer-scope: SHARED
:sensitivity: PUBLIC
:classification: REFERENCE
:allowed-roles: MANAGER, ADMINISTRATOR
:related-documents: DOC-001, DOC-002

== Overview

This is the document body.
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".adoc", delete=False) as f:
            f.write(content)
            f.flush()
            
            parser = AsciiDocParser()
            result = parser.parse(Path(f.name))
            
            assert isinstance(result, ParsedDocument)
            assert result.metadata.document_id == "TEST-001"
            assert result.metadata.title == "Test Title"
            assert result.metadata.source_type == "PLATFORM"
            assert result.metadata.customer_scope == "SHARED"
            assert result.metadata.sensitivity == "PUBLIC"
            assert result.metadata.classification == "REFERENCE"
            assert result.metadata.allowed_roles == ["MANAGER", "ADMINISTRATOR"]
            assert result.metadata.related_documents == ["DOC-001", "DOC-002"]
            assert "== Overview" in result.body
            assert "This is the document body." in result.body

    def test_metadata_extraction(self):
        """Test that metadata is correctly extracted from document header."""
        content = """= Test
:doc-id: TEST-001
:title: Test Title
:source-type: COMPLIANCE
:customer-scope: ALPHA
:sensitivity: RESTRICTED
:classification: POLICY

Body content here.
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".adoc", delete=False) as f:
            f.write(content)
            f.flush()
            
            parser = AsciiDocParser()
            result = parser.parse(Path(f.name))
            
            assert result.metadata.document_id == "TEST-001"
            assert result.metadata.title == "Test Title"
            assert result.metadata.source_type == "COMPLIANCE"
            assert result.metadata.customer_scope == "ALPHA"
            assert result.metadata.sensitivity == "RESTRICTED"
            assert result.metadata.classification == "POLICY"

    def test_body_extraction_preserves_content(self):
        """Test that document body is preserved exactly as written."""
        content = """= Test
:doc-id: TEST-001
:title: Test Title
:source-type: PLATFORM
:customer-scope: SHARED
:sensitivity: PUBLIC
:classification: REFERENCE

== Section 1

Some content here.

== Section 2

More content.

* List item 1
* List item 2
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".adoc", delete=False) as f:
            f.write(content)
            f.flush()
            
            parser = AsciiDocParser()
            result = parser.parse(Path(f.name))
            
            assert "== Section 1" in result.body
            assert "Some content here." in result.body
            assert "== Section 2" in result.body
            assert "More content." in result.body
            assert "* List item 1" in result.body
            assert "* List item 2" in result.body

    def test_parse_comma_separated_metadata(self):
        """Test that comma-separated values are converted to lists."""
        content = """= Test
:doc-id: TEST-001
:title: Test Title
:source-type: PLATFORM
:customer-scope: SHARED
:sensitivity: PUBLIC
:classification: REFERENCE
:allowed-roles: MAKER, CHECKER, MANAGER, ADMINISTRATOR
:related-documents: DOC-001, DOC-002, DOC-003

Body content.
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".adoc", delete=False) as f:
            f.write(content)
            f.flush()
            
            parser = AsciiDocParser()
            result = parser.parse(Path(f.name))
            
            assert result.metadata.allowed_roles == ["MAKER", "CHECKER", "MANAGER", "ADMINISTRATOR"]
            assert result.metadata.related_documents == ["DOC-001", "DOC-002", "DOC-003"]

    def test_parse_with_whitespace_in_comma_separated_values(self):
        """Test that whitespace is stripped from comma-separated values."""
        content = """= Test
:doc-id: TEST-001
:title: Test Title
:source-type: PLATFORM
:customer-scope: SHARED
:sensitivity: PUBLIC
:classification: REFERENCE
:allowed-roles: MAKER , CHECKER , MANAGER

Body content.
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".adoc", delete=False) as f:
            f.write(content)
            f.flush()
            
            parser = AsciiDocParser()
            result = parser.parse(Path(f.name))
            
            assert result.metadata.allowed_roles == ["MAKER", "CHECKER", "MANAGER"]

    def test_missing_required_metadata_field(self):
        """Test that missing required metadata fields raise an exception."""
        content = """= Test
:doc-id: TEST-001
:title: Test Title
:source-type: PLATFORM
:customer-scope: SHARED
:sensitivity: PUBLIC
# Missing classification field

Body content.
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".adoc", delete=False) as f:
            f.write(content)
            f.flush()
            
            parser = AsciiDocParser()
            with pytest.raises(MissingRequiredMetadataError) as exc_info:
                parser.parse(Path(f.name))
            
            assert "classification" in str(exc_info.value)

    def test_multiple_missing_required_metadata_fields(self):
        """Test that multiple missing required fields are all reported."""
        content = """= Test
:doc-id: TEST-001
:title: Test Title
# Missing source-type, customer-scope, sensitivity, classification

Body content.
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".adoc", delete=False) as f:
            f.write(content)
            f.flush()
            
            parser = AsciiDocParser()
            with pytest.raises(MissingRequiredMetadataError) as exc_info:
                parser.parse(Path(f.name))
            
            error_message = str(exc_info.value)
            assert "source-type" in error_message
            assert "customer-scope" in error_message
            assert "sensitivity" in error_message
            assert "classification" in error_message

    def test_empty_optional_metadata_fields(self):
        """Test that empty optional metadata fields result in empty lists."""
        content = """= Test
:doc-id: TEST-001
:title: Test Title
:source-type: PLATFORM
:customer-scope: SHARED
:sensitivity: PUBLIC
:classification: REFERENCE
:allowed-roles:
:related-documents:

Body content.
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".adoc", delete=False) as f:
            f.write(content)
            f.flush()
            
            parser = AsciiDocParser()
            result = parser.parse(Path(f.name))
            
            assert result.metadata.allowed_roles == []
            assert result.metadata.related_documents == []

    def test_missing_optional_metadata_fields(self):
        """Test that missing optional metadata fields default to empty lists."""
        content = """= Test
:doc-id: TEST-001
:title: Test Title
:source-type: PLATFORM
:customer-scope: SHARED
:sensitivity: PUBLIC
:classification: REFERENCE

Body content.
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".adoc", delete=False) as f:
            f.write(content)
            f.flush()
            
            parser = AsciiDocParser()
            result = parser.parse(Path(f.name))
            
            assert result.metadata.allowed_roles == []
            assert result.metadata.related_documents == []

    def test_file_not_found_error(self):
        """Test that parsing a non-existent file raises FileNotFoundError."""
        parser = AsciiDocParser()
        with pytest.raises(FileNotFoundError):
            parser.parse(Path("/nonexistent/file.adoc"))

    def test_ignores_blank_metadata_values(self):
        """Test that blank metadata values are ignored."""
        content = """= Test
:doc-id: TEST-001
:title: Test Title
:source-type: PLATFORM
:customer-scope: SHARED
:sensitivity: PUBLIC
:classification: REFERENCE
:blank-field:
:another-blank:   

Body content.
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".adoc", delete=False) as f:
            f.write(content)
            f.flush()
            
            parser = AsciiDocParser()
            result = parser.parse(Path(f.name))
            
            # Should parse successfully, blank fields are ignored
            assert result.metadata.document_id == "TEST-001"

    def test_preserves_body_formatting(self):
        """Test that body formatting including newlines is preserved."""
        content = """= Test
:doc-id: TEST-001
:title: Test Title
:source-type: PLATFORM
:customer-scope: SHARED
:sensitivity: PUBLIC
:classification: REFERENCE

Line 1
Line 2

Line 3 (after blank line)
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".adoc", delete=False) as f:
            f.write(content)
            f.flush()
            
            parser = AsciiDocParser()
            result = parser.parse(Path(f.name))
            
            assert "Line 1" in result.body
            assert "Line 2" in result.body
            assert "Line 3 (after blank line)" in result.body

    def test_document_with_empty_body(self):
        """Test parsing a document with only metadata and no body."""
        content = """= Test
:doc-id: TEST-001
:title: Test Title
:source-type: PLATFORM
:customer-scope: SHARED
:sensitivity: PUBLIC
:classification: REFERENCE
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".adoc", delete=False) as f:
            f.write(content)
            f.flush()
            
            parser = AsciiDocParser()
            result = parser.parse(Path(f.name))
            
            assert result.body == ""
            assert result.metadata.document_id == "TEST-001"
