"""Metadata validation and normalization for enterprise documents."""

import logging
from enum import Enum
from typing import List

from pydantic import BaseModel

from app.models.document_metadata import DocumentMetadata
from app.models.parsed_document import ParsedDocument

logger = logging.getLogger(__name__)


class SourceType(str, Enum):
    """Allowed source types for documents."""

    PLATFORM = "PLATFORM"
    CUSTOMER = "CUSTOMER"
    OPERATIONS = "OPERATIONS"
    COMPLIANCE = "COMPLIANCE"


class Classification(str, Enum):
    """Allowed classification types for documents."""

    REFERENCE = "REFERENCE"
    PROCEDURE = "PROCEDURE"
    POLICY = "POLICY"


class CustomerScope(str, Enum):
    """Allowed customer scope values for documents."""

    PLATFORM = "PLATFORM"
    SHARED = "SHARED"
    BANK_ALPHA = "BANK_ALPHA"
    BANK_BETA = "BANK_BETA"


class Sensitivity(str, Enum):
    """Allowed sensitivity levels for documents."""

    PUBLIC = "PUBLIC"
    INTERNAL = "INTERNAL"
    CONFIDENTIAL = "CONFIDENTIAL"


class InvalidMetadataValueError(Exception):
    """Raised when a metadata field contains an invalid enum value."""

    pass


class InvalidRelationshipError(Exception):
    """Raised when a related document reference does not exist."""

    pass


class MetadataValidationReport(BaseModel):
    """Report summarizing metadata validation results."""

    total_documents: int
    valid_documents: int
    invalid_documents: int
    warnings: List[str]
    errors: List[str]


class MetadataValidator:
    """Validates and normalizes document metadata.
    
    This validator ensures that metadata fields conform to allowed enum values,
    normalizes values (trimming, uppercase conversion), and validates that
    related document references exist in the knowledge base.
    """

    def __init__(self):
        """Initialize the metadata validator."""
        self.source_type_values = {e.value for e in SourceType}
        self.classification_values = {e.value for e in Classification}
        self.customer_scope_values = {e.value for e in CustomerScope}
        self.sensitivity_values = {e.value for e in Sensitivity}

    def validate_enum_values(self, metadata: DocumentMetadata) -> None:
        """Validate that enum fields contain allowed values.
        
        Args:
            metadata: DocumentMetadata to validate.
            
        Raises:
            InvalidMetadataValueError: If any enum field has an invalid value.
        """
        errors = []

        if metadata.source_type not in self.source_type_values:
            errors.append(
                f"Invalid source_type '{metadata.source_type}'. "
                f"Allowed values: {', '.join(sorted(self.source_type_values))}"
            )

        if metadata.classification not in self.classification_values:
            errors.append(
                f"Invalid classification '{metadata.classification}'. "
                f"Allowed values: {', '.join(sorted(self.classification_values))}"
            )

        if metadata.customer_scope not in self.customer_scope_values:
            errors.append(
                f"Invalid customer_scope '{metadata.customer_scope}'. "
                f"Allowed values: {', '.join(sorted(self.customer_scope_values))}"
            )

        if metadata.sensitivity not in self.sensitivity_values:
            errors.append(
                f"Invalid sensitivity '{metadata.sensitivity}'. "
                f"Allowed values: {', '.join(sorted(self.sensitivity_values))}"
            )

        if errors:
            raise InvalidMetadataValueError(
                f"Invalid metadata values for document '{metadata.document_id}': "
                f"; ".join(errors)
            )

    def normalize_metadata(self, metadata: DocumentMetadata) -> DocumentMetadata:
        """Normalize metadata fields.
        
        Trims whitespace and converts enum fields to uppercase.
        
        Args:
            metadata: DocumentMetadata to normalize.
            
        Returns:
            Normalized DocumentMetadata.
        """
        # Get the raw data before Pydantic validators
        normalized_data = {
            "document_id": metadata.document_id.strip(),
            "title": metadata.title.strip(),
            "source_type": metadata.source_type.strip().upper(),
            "customer_scope": metadata.customer_scope.strip().upper(),
            "sensitivity": metadata.sensitivity.strip().upper(),
            "classification": metadata.classification.strip().upper(),
            "allowed_roles": [role.strip().upper() for role in metadata.allowed_roles],
            "related_documents": [doc.strip() for doc in metadata.related_documents],
        }

        return DocumentMetadata(**normalized_data)

    def validate_relationships(
        self, metadata: DocumentMetadata, all_document_ids: set[str]
    ) -> List[str]:
        """Validate that related document references exist.
        
        Args:
            metadata: DocumentMetadata to validate.
            all_document_ids: Set of all document IDs in the knowledge base.
            
        Returns:
            List of warning messages for missing references.
        """
        warnings = []

        for related_doc in metadata.related_documents:
            if related_doc not in all_document_ids:
                warnings.append(
                    f"Document '{metadata.document_id}' references non-existent "
                    f"related document '{related_doc}'"
                )
                logger.warning(
                    f"Document {metadata.document_id} references missing related document: {related_doc}"
                )

        return warnings

    def validate_document(
        self, document: ParsedDocument, all_document_ids: set[str]
    ) -> tuple[DocumentMetadata, List[str]]:
        """Validate and normalize a single document's metadata.
        
        Args:
            document: ParsedDocument to validate.
            all_document_ids: Set of all document IDs in the knowledge base.
            
        Returns:
            Tuple of (normalized_metadata, warnings).
            
        Raises:
            InvalidMetadataValueError: If enum validation fails.
        """
        # Normalize first
        normalized_metadata = self.normalize_metadata(document.metadata)

        # Validate enum values
        self.validate_enum_values(normalized_metadata)

        # Validate relationships
        warnings = self.validate_relationships(normalized_metadata, all_document_ids)

        return normalized_metadata, warnings

    def validate_all_documents(
        self, documents: List[ParsedDocument]
    ) -> tuple[List[DocumentMetadata], MetadataValidationReport]:
        """Validate and normalize all documents.
        
        Args:
            documents: List of ParsedDocument objects to validate.
            
        Returns:
            Tuple of (normalized_metadata_list, validation_report).
        """
        total_documents = len(documents)
        valid_documents = 0
        invalid_documents = 0
        all_warnings: List[str] = []
        all_errors: List[str] = []
        normalized_metadata_list: List[DocumentMetadata] = []

        # Collect all document IDs for relationship validation
        all_document_ids = {doc.metadata.document_id for doc in documents}

        for document in documents:
            try:
                normalized_metadata, warnings = self.validate_document(
                    document, all_document_ids
                )
                normalized_metadata_list.append(normalized_metadata)
                all_warnings.extend(warnings)
                valid_documents += 1
            except InvalidMetadataValueError as e:
                all_errors.append(str(e))
                invalid_documents += 1
                logger.error(f"Validation failed for document {document.metadata.document_id}: {e}")

        report = MetadataValidationReport(
            total_documents=total_documents,
            valid_documents=valid_documents,
            invalid_documents=invalid_documents,
            warnings=all_warnings,
            errors=all_errors,
        )

        return normalized_metadata_list, report
