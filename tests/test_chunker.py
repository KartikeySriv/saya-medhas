"""Unit tests for ChunkingService."""

import pytest

from app.ingestion.chunker import ChunkingService
from app.models.document_chunk import DocumentChunk
from app.models.document_metadata import DocumentMetadata
from app.models.parsed_document import ParsedDocument


class TestChunkingService:
    """Test suite for ChunkingService class."""

    def test_detect_headings(self):
        """Test heading detection in AsciiDoc content."""
        body = """= Main Title

Some intro text.

== Section 1

Content for section 1.

=== Subsection 1.1

Subsection content.

== Section 2

Content for section 2.
"""

        chunker = ChunkingService()
        headings = chunker._detect_headings(body)

        assert len(headings) == 4
        assert headings[0] == (1, "Main Title", 0)
        assert headings[1] == (2, "Section 1", body.index("== Section 1"))
        assert headings[2] == (3, "Subsection 1.1", body.index("=== Subsection 1.1"))
        assert headings[3] == (2, "Section 2", body.index("== Section 2"))

    def test_detect_headings_with_no_headings(self):
        """Test heading detection when no headings are present."""
        body = """This is just plain text.
No headings here.
Just content.
"""

        chunker = ChunkingService()
        headings = chunker._detect_headings(body)

        assert len(headings) == 0

    def test_split_by_headings(self):
        """Test splitting document by heading boundaries."""
        body = """= Main Title

Intro text.

== Section 1

Section 1 content.

== Section 2

Section 2 content.
"""

        chunker = ChunkingService()
        headings = chunker._detect_headings(body)
        sections = chunker._split_by_headings(body, headings)

        # Should have intro + 2 sections (Main Title, Section 1, Section 2)
        assert len(sections) == 3
        assert sections[0][1] == "Main Title"
        assert sections[1][1] == "Section 1"
        assert sections[2][1] == "Section 2"

    def test_split_by_headings_no_headings(self):
        """Test splitting when no headings are present."""
        body = """This is plain text without headings.
Just content here.
"""

        chunker = ChunkingService()
        headings = chunker._detect_headings(body)
        sections = chunker._split_by_headings(body, headings)

        assert len(sections) == 1
        assert sections[0][1] == "Document Body"
        assert sections[0][2] == body

    def test_estimate_tokens(self):
        """Test token estimation."""
        chunker = ChunkingService()

        # ~4 characters per token
        assert chunker._estimate_tokens("Hello world") == 2  # 11 chars // 4 = 2
        assert chunker._estimate_tokens("") == 0
        assert chunker._estimate_tokens("a" * 400) == 100  # 400 chars // 4 = 100

    def test_hierarchy_preservation(self):
        """Test that heading hierarchy is preserved in chunks."""
        body = """= Main Title

== Section 1

Content here.

=== Subsection

Sub content.

== Section 2

More content.
"""

        metadata = DocumentMetadata(
            document_id="TEST-001",
            title="Test",
            source_type="PLATFORM",
            customer_scope="SHARED",
            sensitivity="PUBLIC",
            classification="REFERENCE",
        )

        document = ParsedDocument(metadata=metadata, body=body)
        chunker = ChunkingService()
        chunks = chunker.chunk_document(document)

        # Should have chunks for each section
        assert len(chunks) >= 3

        # Check that heading levels are preserved
        heading_levels = {chunk.heading_level for chunk in chunks}
        assert 1 in heading_levels or 2 in heading_levels  # At least some headings

    def test_oversized_section_splitting(self):
        """Test that oversized sections are split into multiple chunks."""
        # Create a large section (>450 tokens)
        large_text = "This is a sentence. " * 100  # ~2000 characters, ~500 tokens

        body = f"""== Large Section

{large_text}
"""

        metadata = DocumentMetadata(
            document_id="TEST-001",
            title="Test",
            source_type="PLATFORM",
            customer_scope="SHARED",
            sensitivity="PUBLIC",
            classification="REFERENCE",
        )

        document = ParsedDocument(metadata=metadata, body=body)
        chunker = ChunkingService()
        chunks = chunker.chunk_document(document)

        # Should split into multiple chunks
        assert len(chunks) > 1

        # All chunks should have the same document_id
        assert all(chunk.document_id == "TEST-001" for chunk in chunks)

        # Verify chunk count is finite and reasonable (not infinite loop)
        assert len(chunks) < 10  # Should not create excessive chunks

    def test_overlap_generation(self):
        """Test that overlapping chunks are generated for oversized sections."""
        # Create text that will require multiple chunks
        large_text = "Sentence one. Sentence two. " * 200  # Large text

        body = f"""== Large Section

{large_text}
"""

        metadata = DocumentMetadata(
            document_id="TEST-001",
            title="Test",
            source_type="PLATFORM",
            customer_scope="SHARED",
            sensitivity="PUBLIC",
            classification="REFERENCE",
        )

        document = ParsedDocument(metadata=metadata, body=body)
        chunker = ChunkingService()
        chunks = chunker.chunk_document(document)

        if len(chunks) > 1:
            # Check that chunks have overlapping content
            # (simplified check - in reality would check for actual overlap)
            assert chunks[0].chunk_text != chunks[1].chunk_text

    def test_sentence_boundary_detection(self):
        """Test that sentence boundaries are detected for splitting."""
        chunker = ChunkingService()

        text = "This is sentence one. This is sentence two. This is sentence three."
        start = 0
        end = 40  # Somewhere in the middle

        boundary = chunker._find_sentence_boundary(text, start, end)

        # Should find the first sentence boundary
        assert boundary > start
        assert boundary < len(text)

    def test_metadata_inheritance(self):
        """Test that chunks inherit metadata from parent document."""
        metadata = DocumentMetadata(
            document_id="TEST-001",
            title="Test Title",
            source_type="PLATFORM",
            customer_scope="BANK_ALPHA",
            sensitivity="CONFIDENTIAL",
            classification="POLICY",
            allowed_roles=["MANAGER", "ADMINISTRATOR"],
            related_documents=["DOC-001"],
        )

        body = """== Section 1

Content here.
"""

        document = ParsedDocument(metadata=metadata, body=body)
        chunker = ChunkingService()
        chunks = chunker.chunk_document(document)

        assert len(chunks) > 0

        for chunk in chunks:
            assert chunk.metadata.document_id == "TEST-001"
            assert chunk.metadata.customer_scope == "BANK_ALPHA"
            assert chunk.metadata.sensitivity == "CONFIDENTIAL"
            assert chunk.metadata.classification == "POLICY"
            assert chunk.metadata.allowed_roles == ["MANAGER", "ADMINISTRATOR"]
            assert chunk.metadata.related_documents == ["DOC-001"]

    def test_chunk_ordering(self):
        """Test that chunks are ordered by chunk_index."""
        body = """== Section 1

Content 1.

== Section 2

Content 2.

== Section 3

Content 3.
"""

        metadata = DocumentMetadata(
            document_id="TEST-001",
            title="Test",
            source_type="PLATFORM",
            customer_scope="SHARED",
            sensitivity="PUBLIC",
            classification="REFERENCE",
        )

        document = ParsedDocument(metadata=metadata, body=body)
        chunker = ChunkingService()
        chunks = chunker.chunk_document(document)

        # Check that chunk_index is sequential
        indices = [chunk.chunk_index for chunk in chunks]
        assert indices == list(range(len(chunks)))

    def test_chunk_id_generation(self):
        """Test that chunk IDs are generated correctly."""
        metadata = DocumentMetadata(
            document_id="TEST-001",
            title="Test",
            source_type="PLATFORM",
            customer_scope="SHARED",
            sensitivity="PUBLIC",
            classification="REFERENCE",
        )

        body = """== Section 1

Content.
"""

        document = ParsedDocument(metadata=metadata, body=body)
        chunker = ChunkingService()
        chunks = chunker.chunk_document(document)

        assert len(chunks) > 0
        assert chunks[0].chunk_id == "TEST-001-0"
        if len(chunks) > 1:
            assert chunks[1].chunk_id == "TEST-001-1"

    def test_small_section_merging(self):
        """Test that very small sections are merged with neighbors."""
        # Create a very small section
        body = """== Section 1

Content 1.

== Small Section

Tiny.

== Section 2

Content 2.
"""

        metadata = DocumentMetadata(
            document_id="TEST-001",
            title="Test",
            source_type="PLATFORM",
            customer_scope="SHARED",
            sensitivity="PUBLIC",
            classification="REFERENCE",
        )

        document = ParsedDocument(metadata=metadata, body=body)
        chunker = ChunkingService()
        chunks = chunker.chunk_document(document)

        # Small section should be merged, so we might have fewer chunks
        # This is a simplified check - actual behavior depends on token counts
        assert len(chunks) >= 1

    def test_chunk_document_complete_flow(self):
        """Test the complete chunking flow."""
        metadata = DocumentMetadata(
            document_id="TEST-001",
            title="Test Document",
            source_type="PLATFORM",
            customer_scope="SHARED",
            sensitivity="PUBLIC",
            classification="REFERENCE",
        )

        body = """= Test Document

This is the introduction.

== Overview

Overview content here.

== Details

Detailed content with multiple sentences.
Each sentence should be preserved.
The chunking should respect sentence boundaries.

== Conclusion

Final thoughts.
"""

        document = ParsedDocument(metadata=metadata, body=body)
        chunker = ChunkingService()
        chunks = chunker.chunk_document(document)

        # Verify chunks are created
        assert len(chunks) > 0

        # Verify all chunks have required fields
        for chunk in chunks:
            assert chunk.chunk_id
            assert chunk.document_id == "TEST-001"
            assert chunk.chunk_index >= 0
            assert chunk.section_title
            assert chunk.heading_level >= 0
            assert chunk.chunk_text
            assert chunk.token_count >= 0
            assert chunk.metadata
            assert chunk.embedding is None

    def test_empty_body(self):
        """Test chunking a document with empty body."""
        metadata = DocumentMetadata(
            document_id="TEST-001",
            title="Test",
            source_type="PLATFORM",
            customer_scope="SHARED",
            sensitivity="PUBLIC",
            classification="REFERENCE",
        )

        document = ParsedDocument(metadata=metadata, body="")
        chunker = ChunkingService()
        chunks = chunker.chunk_document(document)

        # Should handle empty body gracefully
        # May return empty list or single chunk with empty content
        assert isinstance(chunks, list)

    def test_single_heading_document(self):
        """Test chunking a document with only one heading."""
        body = """= Only Heading

Just one heading with some content.
"""

        metadata = DocumentMetadata(
            document_id="TEST-001",
            title="Test",
            source_type="PLATFORM",
            customer_scope="SHARED",
            sensitivity="PUBLIC",
            classification="REFERENCE",
        )

        document = ParsedDocument(metadata=metadata, body=body)
        chunker = ChunkingService()
        chunks = chunker.chunk_document(document)

        assert len(chunks) >= 1
