from app.database.database import SessionLocal
from app.database.repository import EnterpriseKnowledgeRepository
from app.embeddings.embedding_service import EmbeddingService
from app.retrieval.search_service import SemanticSearchService


def print_result(result):
    print("\n" + "=" * 70)
    print(f"Rank              : {result.rank}")
    print(f"Similarity        : {result.similarity_score:.4f}")
    print(f"Document ID       : {result.document_id}")
    print(f"Document Title    : {result.document_title}")
    print(f"Section           : {result.section_title}")
    print(f"Customer Scope    : {result.document_customer_scope}")
    print(f"Source Type       : {result.document_source_type}")
    print(f"Classification    : {result.document_classification}")
    print(f"Sensitivity       : {result.document_sensitivity}")
    print("-" * 70)
    print(result.chunk_text[:350])
    print("=" * 70)


def main():

    print("=" * 70)
    print("SAYA MEDHAS - SEMANTIC SEARCH DEMO")
    print("=" * 70)

    db = SessionLocal()

    repository = EnterpriseKnowledgeRepository(db)

    if repository.count_documents() == 0:
        print("\nNo documents found.")
        print("Run:")
        print("python -m scripts.test_ingestion")
        print("first.")
        db.close()
        return

    print(f"\nKnowledge Base Ready")
    print(f"Documents : {repository.count_documents()}")
    print(f"Chunks    : {repository.count_chunks()}")

    embedding_service = EmbeddingService()

    search_service = SemanticSearchService(
        db,
        embedding_service,
    )

    while True:

        print("\n")
        query = input("Ask a question (type 'exit' to quit): ").strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        try:

            results = search_service.search(
                query=query,
                top_k=3,
            )

            if not results:
                print("\nNo matching chunks found.")
                continue

            print("\nTop Results")

            for result in results:
                print_result(result)

        except Exception as e:
            print(f"\nSearch failed : {e}")

    db.close()

    print("\nAlright. See you later!")


if __name__ == "__main__":
    main()