from pathlib import Path

from app.ingestion.loader import KnowledgeBaseLoader
from app.ingestion.parser import AsciiDocParser
from app.ingestion.metadata_validator import MetadataValidator
from app.ingestion.chunker import ChunkingService


def main():
    print("=" * 70)
    print("SAYA-MEDHAS INGESTION TEST")
    print("=" * 70)

    # Initialize components
    knowledge_base_path = Path("knowledge-base")
    loader = KnowledgeBaseLoader(knowledge_base_path)
    parser = AsciiDocParser()
    validator = MetadataValidator()
    chunker = ChunkingService()

    # Discover all .adoc files
    files = loader.discover_documents()

    print(f"\nDocuments Found: {len(files)}")

    # Collect all document IDs for relationship validation
    all_document_ids = set()
    parsed_documents = []

    total_chunks = 0

    # First pass: parse all documents to collect IDs
    for file_path in files:
        parsed = parser.parse(file_path)
        parsed_documents.append((file_path, parsed))
        all_document_ids.add(parsed.metadata.document_id)

    # Second pass: validate and chunk each document
    for file_path, parsed in parsed_documents:
        print("\n" + "-" * 60)
        print(f"File: {file_path.name}")

        print("\nDocument Metadata:")
        print(f"  Document ID: {parsed.metadata.document_id}")
        print(f"  Title: {parsed.metadata.title}")
        print(f"  Source Type: {parsed.metadata.source_type}")
        print(f"  Customer Scope: {parsed.metadata.customer_scope}")
        print(f"  Sensitivity: {parsed.metadata.sensitivity}")
        print(f"  Classification: {parsed.metadata.classification}")
        print(f"  Allowed Roles: {parsed.metadata.allowed_roles}")
        print(f"  Related Documents: {parsed.metadata.related_documents}")

        # Validate metadata
        try:
            normalized_metadata, warnings = validator.validate_document(parsed, all_document_ids)
            print("\nValidation: PASSED")
            if warnings:
                print(f"Warnings: {warnings}")
        except Exception as e:
            print(f"\nValidation: FAILED - {e}")
            continue

        # Chunk the document
        chunks = chunker.chunk_document(parsed)

        print(f"\nChunks Created: {len(chunks)}")
        total_chunks += len(chunks)

        if chunks:
            print("\nFirst Chunk Details:")
            print(f"  Chunk ID: {chunks[0].chunk_id}")
            print(f"  Chunk Index: {chunks[0].chunk_index}")
            print(f"  Section Title: {chunks[0].section_title}")
            print(f"  Heading Level: {chunks[0].heading_level}")
            print(f"  Token Count: {chunks[0].token_count}")
            print(f"  Metadata (inherited from document):")
            print(f"    Document ID: {chunks[0].metadata.document_id}")
            print(f"    Customer Scope: {chunks[0].metadata.customer_scope}")
            print(f"    Sensitivity: {chunks[0].metadata.sensitivity}")

    print("\n" + "=" * 70)
    print(f"TOTAL DOCUMENTS: {len(files)}")
    print(f"TOTAL CHUNKS: {total_chunks}")
    print("=" * 70)


if __name__ == "__main__":
    main()