"""Unit tests for MetadataValidator."""

import pytest

from app.ingestion.metadata_validator import (
    MetadataValidator,
    InvalidMetadataValueError,
    MetadataValidationReport,
    SourceType,
    Classification,
    CustomerScope,
    Sensitivity,
)
from app.models.document_metadata import DocumentMetadata
from app.models.parsed_document import ParsedDocument


class TestMetadataValidator:
    """Test suite for MetadataValidator class."""

    def test_validate_enum_values_with_valid_metadata(self):
        """Test validation with valid enum values."""
        metadata = DocumentMetadata(
            document_id="TEST-001",
            title="Test Title",
            source_type="PLATFORM",
            customer_scope="SHARED",
            sensitivity="PUBLIC",
            classification="REFERENCE",
        )

        validator = MetadataValidator()
        validator.validate_enum_values(metadata)  # Should not raise

    def test_validate_enum_values_with_invalid_source_type(self):
        """Test validation fails with invalid source_type."""
        metadata = DocumentMetadata(
            document_id="TEST-001",
            title="Test Title",
            source_type="INVALID_TYPE",
            customer_scope="SHARED",
            sensitivity="PUBLIC",
            classification="REFERENCE",
        )

        validator = MetadataValidator()
        with pytest.raises(InvalidMetadataValueError) as exc_info:
            validator.validate_enum_values(metadata)

        assert "source_type" in str(exc_info.value)
        assert "INVALID_TYPE" in str(exc_info.value)

    def test_validate_enum_values_with_invalid_classification(self):
        """Test validation fails with invalid classification."""
        metadata = DocumentMetadata(
            document_id="TEST-001",
            title="Test Title",
            source_type="PLATFORM",
            customer_scope="SHARED",
            sensitivity="PUBLIC",
            classification="INVALID_CLASS",
        )

        validator = MetadataValidator()
        with pytest.raises(InvalidMetadataValueError) as exc_info:
            validator.validate_enum_values(metadata)

        assert "classification" in str(exc_info.value)

    def test_validate_enum_values_with_invalid_customer_scope(self):
        """Test validation fails with invalid customer_scope."""
        metadata = DocumentMetadata(
            document_id="TEST-001",
            title="Test Title",
            source_type="PLATFORM",
            customer_scope="INVALID_SCOPE",
            sensitivity="PUBLIC",
            classification="REFERENCE",
        )

        validator = MetadataValidator()
        with pytest.raises(InvalidMetadataValueError) as exc_info:
            validator.validate_enum_values(metadata)

        assert "customer_scope" in str(exc_info.value)

    def test_validate_enum_values_with_invalid_sensitivity(self):
        """Test validation fails with invalid sensitivity."""
        metadata = DocumentMetadata(
            document_id="TEST-001",
            title="Test Title",
            source_type="PLATFORM",
            customer_scope="SHARED",
            sensitivity="INVALID_SENS",
            classification="REFERENCE",
        )

        validator = MetadataValidator()
        with pytest.raises(InvalidMetadataValueError) as exc_info:
            validator.validate_enum_values(metadata)

        assert "sensitivity" in str(exc_info.value)

    def test_normalize_metadata_trims_whitespace(self):
        """Test that normalization trims whitespace from fields."""
        metadata = DocumentMetadata(
            document_id="  TEST-001  ",
            title="  Test Title  ",
            source_type="  PLATFORM  ",
            customer_scope="  SHARED  ",
            sensitivity="  PUBLIC  ",
            classification="  REFERENCE  ",
        )

        validator = MetadataValidator()
        normalized = validator.normalize_metadata(metadata)

        assert normalized.document_id == "TEST-001"
        assert normalized.title == "Test Title"
        assert normalized.source_type == "PLATFORM"
        assert normalized.customer_scope == "SHARED"
        assert normalized.sensitivity == "PUBLIC"
        assert normalized.classification == "REFERENCE"

    def test_normalize_metadata_converts_to_uppercase(self):
        """Test that normalization converts enum fields to uppercase."""
        metadata = DocumentMetadata(
            document_id="test-001",
            title="Test Title",
            source_type="platform",
            customer_scope="shared",
            sensitivity="public",
            classification="reference",
        )

        validator = MetadataValidator()
        normalized = validator.normalize_metadata(metadata)

        assert normalized.source_type == "PLATFORM"
        assert normalized.customer_scope == "SHARED"
        assert normalized.sensitivity == "PUBLIC"
        assert normalized.classification == "REFERENCE"

    def test_normalize_metadata_normalizes_list_items(self):
        """Test that normalization trims and uppercases list items."""
        metadata = DocumentMetadata(
            document_id="TEST-001",
            title="Test Title",
            source_type="PLATFORM",
            customer_scope="SHARED",
            sensitivity="PUBLIC",
            classification="REFERENCE",
            allowed_roles=["  manager  ", "  administrator  "],
            related_documents=["  doc-001  ", "  doc-002  "],
        )

        validator = MetadataValidator()
        normalized = validator.normalize_metadata(metadata)

        assert normalized.allowed_roles == ["MANAGER", "ADMINISTRATOR"]
        assert normalized.related_documents == ["doc-001", "doc-002"]

    def test_validate_relationships_with_valid_references(self):
        """Test relationship validation with valid references."""
        metadata = DocumentMetadata(
            document_id="TEST-001",
            title="Test Title",
            source_type="PLATFORM",
            customer_scope="SHARED",
            sensitivity="PUBLIC",
            classification="REFERENCE",
            related_documents=["DOC-001", "DOC-002"],
        )

        all_document_ids = {"TEST-001", "DOC-001", "DOC-002"}

        validator = MetadataValidator()
        warnings = validator.validate_relationships(metadata, all_document_ids)

        assert warnings == []

    def test_validate_relationships_with_invalid_references(self):
        """Test relationship validation with invalid references."""
        metadata = DocumentMetadata(
            document_id="TEST-001",
            title="Test Title",
            source_type="PLATFORM",
            customer_scope="SHARED",
            sensitivity="PUBLIC",
            classification="REFERENCE",
            related_documents=["DOC-001", "MISSING-DOC"],
        )

        all_document_ids = {"TEST-001", "DOC-001"}

        validator = MetadataValidator()
        warnings = validator.validate_relationships(metadata, all_document_ids)

        assert len(warnings) == 1
        assert "MISSING-DOC" in warnings[0]

    def test_validate_document_success(self):
        """Test successful validation of a single document."""
        metadata = DocumentMetadata(
            document_id="TEST-001",
            title="Test Title",
            source_type="platform",  # Will be normalized
            customer_scope="shared",
            sensitivity="public",
            classification="reference",
        )

        document = ParsedDocument(metadata=metadata, body="Test body")
        all_document_ids = {"TEST-001"}

        validator = MetadataValidator()
        normalized_metadata, warnings = validator.validate_document(document, all_document_ids)

        assert normalized_metadata.source_type == "PLATFORM"
        assert warnings == []

    def test_validate_document_with_invalid_enum(self):
        """Test document validation fails with invalid enum."""
        metadata = DocumentMetadata(
            document_id="TEST-001",
            title="Test Title",
            source_type="INVALID",
            customer_scope="SHARED",
            sensitivity="PUBLIC",
            classification="REFERENCE",
        )

        document = ParsedDocument(metadata=metadata, body="Test body")
        all_document_ids = {"TEST-001"}

        validator = MetadataValidator()
        with pytest.raises(InvalidMetadataValueError):
            validator.validate_document(document, all_document_ids)

    def test_validate_all_documents_success(self):
        """Test validation of all documents with valid metadata."""
        documents = [
            ParsedDocument(
                metadata=DocumentMetadata(
                    document_id="DOC-001",
                    title="Doc 1",
                    source_type="PLATFORM",
                    customer_scope="SHARED",
                    sensitivity="PUBLIC",
                    classification="REFERENCE",
                ),
                body="Body 1",
            ),
            ParsedDocument(
                metadata=DocumentMetadata(
                    document_id="DOC-002",
                    title="Doc 2",
                    source_type="COMPLIANCE",
                    customer_scope="BANK_ALPHA",
                    sensitivity="CONFIDENTIAL",
                    classification="POLICY",
                ),
                body="Body 2",
            ),
        ]

        validator = MetadataValidator()
        normalized_list, report = validator.validate_all_documents(documents)

        assert report.total_documents == 2
        assert report.valid_documents == 2
        assert report.invalid_documents == 0
        assert len(report.errors) == 0
        assert len(normalized_list) == 2

    def test_validate_all_documents_with_invalid_document(self):
        """Test validation report includes invalid documents."""
        documents = [
            ParsedDocument(
                metadata=DocumentMetadata(
                    document_id="DOC-001",
                    title="Doc 1",
                    source_type="PLATFORM",
                    customer_scope="SHARED",
                    sensitivity="PUBLIC",
                    classification="REFERENCE",
                ),
                body="Body 1",
            ),
            ParsedDocument(
                metadata=DocumentMetadata(
                    document_id="DOC-002",
                    title="Doc 2",
                    source_type="INVALID",
                    customer_scope="SHARED",
                    sensitivity="PUBLIC",
                    classification="REFERENCE",
                ),
                body="Body 2",
            ),
        ]

        validator = MetadataValidator()
        normalized_list, report = validator.validate_all_documents(documents)

        assert report.total_documents == 2
        assert report.valid_documents == 1
        assert report.invalid_documents == 1
        assert len(report.errors) == 1
        assert len(normalized_list) == 1

    def test_validate_all_documents_with_relationship_warnings(self):
        """Test validation report includes relationship warnings."""
        documents = [
            ParsedDocument(
                metadata=DocumentMetadata(
                    document_id="DOC-001",
                    title="Doc 1",
                    source_type="PLATFORM",
                    customer_scope="SHARED",
                    sensitivity="PUBLIC",
                    classification="REFERENCE",
                    related_documents=["MISSING-DOC"],
                ),
                body="Body 1",
            ),
        ]

        validator = MetadataValidator()
        normalized_list, report = validator.validate_all_documents(documents)

        assert report.total_documents == 1
        assert report.valid_documents == 1
        assert report.invalid_documents == 0
        assert len(report.warnings) == 1
        assert "MISSING-DOC" in report.warnings[0]

    def test_enum_values(self):
        """Test that enum classes have correct values."""
        assert SourceType.PLATFORM.value == "PLATFORM"
        assert SourceType.CUSTOMER.value == "CUSTOMER"
        assert SourceType.OPERATIONS.value == "OPERATIONS"
        assert SourceType.COMPLIANCE.value == "COMPLIANCE"

        assert Classification.REFERENCE.value == "REFERENCE"
        assert Classification.PROCEDURE.value == "PROCEDURE"
        assert Classification.POLICY.value == "POLICY"

        assert CustomerScope.PLATFORM.value == "PLATFORM"
        assert CustomerScope.SHARED.value == "SHARED"
        assert CustomerScope.BANK_ALPHA.value == "BANK_ALPHA"
        assert CustomerScope.BANK_BETA.value == "BANK_BETA"

        assert Sensitivity.PUBLIC.value == "PUBLIC"
        assert Sensitivity.INTERNAL.value == "INTERNAL"
        assert Sensitivity.CONFIDENTIAL.value == "CONFIDENTIAL"
