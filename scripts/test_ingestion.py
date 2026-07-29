from pathlib import Path

from app.ingestion.loader import KnowledgeBaseLoader
from app.ingestion.parser import AsciiDocParser
from app.ingestion.metadata_validator import MetadataValidator
from app.ingestion.chunker import ChunkingService
from app.embeddings.embedding_service import EmbeddingService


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
    embedding_service = EmbeddingService()

    # Discover all .adoc files
    files = loader.discover_documents()

    print(f"\nDocuments Found: {len(files)}")

    # Collect all document IDs for relationship validation
    all_document_ids = set()
    parsed_documents = []

    total_chunks = 0
    total_embeddings = 0

    # First pass: parse all documents to collect IDs
    for file_path in files:
        parsed = parser.parse(file_path)
        parsed_documents.append((file_path, parsed))
        all_document_ids.add(parsed.metadata.document_id)

    # Second pass: validate, chunk, and embed each document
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

        print(f"\nChunks: {len(chunks)}")

        # Generate embeddings for chunks
        if chunks:
            embedded_chunks = embedding_service.embed_chunks(chunks)
            print(f"Embeddings Generated: {len(embedded_chunks)}")
            
            if embedded_chunks:
                print(f"Embedding Dimension: {len(embedded_chunks[0].embedding)}")
            
            total_chunks += len(chunks)
            total_embeddings += len(embedded_chunks)
        
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Documents: {len(files)}")
    print(f"Chunks: {total_chunks}")
    print(f"Embeddings: {total_embeddings}")
    print(f"Embedding Dimension: 384")
    print("=" * 70)

if __name__ == "__main__":
    main()