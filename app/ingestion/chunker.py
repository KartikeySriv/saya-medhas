"""Structure-aware semantic chunking for enterprise documents."""

import logging
import re
from typing import List, Tuple

from app.models.document_chunk import DocumentChunk
from app.models.document_metadata import DocumentMetadata
from app.models.parsed_document import ParsedDocument

logger = logging.getLogger(__name__)

# Constants for chunking
MAX_CHUNK_TOKENS = 450
CHUNK_OVERLAP_TOKENS = 75
MIN_CHUNK_TOKENS = 50  # Sections smaller than this may be merged
TOKEN_ESTIMATION_RATIO = 4  # Approximate 4 characters per token


class ChunkingService:
    """Performs structure-aware semantic chunking of documents.
    
    This service respects AsciiDoc hierarchy (=, ==, ===) to create logical
    chunks at section boundaries. It avoids mid-sentence splits and ensures
    each chunk inherits metadata from its parent document.
    """

    def chunk_document(self, document: ParsedDocument) -> List[DocumentChunk]:
        """Chunk a parsed document into structure-aware chunks.
        
        Args:
            document: ParsedDocument to chunk.
            
        Returns:
            List of DocumentChunk objects.
        """
        logger.debug(f"Chunking document: {document.metadata.document_id}")

        # Detect headings in the document
        headings = self._detect_headings(document.body)

        # Split document into sections based on headings
        sections = self._split_by_headings(document.body, headings)

        # Split oversized sections and merge small ones
        processed_sections = self._process_sections(sections)

        # Create chunks with inherited metadata
        chunks = self._create_chunks(
            processed_sections, document.metadata, document.metadata.document_id
        )

        logger.info(
            f"Created {len(chunks)} chunks for document: {document.metadata.document_id}"
        )

        return chunks

    def _detect_headings(self, body: str) -> List[Tuple[int, str, int]]:
        """Detect AsciiDoc headings in the document body.
        
        Args:
            body: Document body text.
            
        Returns:
            List of (level, title, position) tuples.
            Level: 1 for =, 2 for ==, 3 for ===
            Title: Heading text
            Position: Character index in body
        """
        headings = []

        # Match AsciiDoc headings: =, ==, === followed by space and title
        heading_pattern = re.compile(r"^(={1,3})\s+(.+)$", re.MULTILINE)

        for match in heading_pattern.finditer(body):
            equals = match.group(1)
            title = match.group(2).strip()
            position = match.start()
            level = len(equals)

            headings.append((level, title, position))

        return headings

    def _split_by_headings(
        self, body: str, headings: List[Tuple[int, str, int]]
    ) -> List[Tuple[int, str, str]]:
        """Split document into sections based on heading boundaries.
        
        Args:
            body: Document body text.
            headings: List of (level, title, position) tuples.
            
        Returns:
            List of (level, title, content) tuples for each section.
        """
        sections = []

        if not headings:
            # No headings found - treat entire body as one section
            sections.append((0, "Document Body", body))
            return sections

        # Add content before first heading as a section
        first_heading_pos = headings[0][2]
        if first_heading_pos > 0:
            intro_content = body[:first_heading_pos].strip()
            if intro_content:
                sections.append((0, "Introduction", intro_content))

        # Split at each heading boundary
        for i, (level, title, pos) in enumerate(headings):
            # Determine end of this section (start of next heading or end of document)
            if i + 1 < len(headings):
                next_pos = headings[i + 1][2]
                content = body[pos:next_pos].strip()
            else:
                content = body[pos:].strip()

            if content:
                sections.append((level, title, content))

        return sections

    def _estimate_tokens(self, text: str) -> int:
        """Estimate token count for a text string.
        
        Uses a simple approximation: ~4 characters per token.
        
        Args:
            text: Text to estimate tokens for.
            
        Returns:
            Estimated token count.
        """
        if not text:
            return 0
        return len(text) // TOKEN_ESTIMATION_RATIO

    def _process_sections(
        self, sections: List[Tuple[int, str, str]]
    ) -> List[Tuple[int, str, str]]:
        """Process sections: split oversized ones and merge small ones.
        
        Args:
            sections: List of (level, title, content) tuples.
            
        Returns:
            Processed list of sections.
        """
        processed = []

        for level, title, content in sections:
            token_count = self._estimate_tokens(content)

            if token_count > MAX_CHUNK_TOKENS:
                # Split oversized section
                split_sections = self._split_oversized_section(level, title, content)
                processed.extend(split_sections)
            else:
                processed.append((level, title, content))

        # Merge very small sections with their parent/neighbor
        processed = self._merge_small_sections(processed)

        return processed

    def _split_oversized_section(
        self, level: int, title: str, content: str
    ) -> List[Tuple[int, str, str]]:
        """Split an oversized section into multiple chunks with overlap.
        
        Args:
            level: Heading level.
            title: Section title.
            content: Section content.
            
        Returns:
            List of split sections.
        """
        chunks = []
        token_count = self._estimate_tokens(content)

        # Calculate approximate character limits
        max_chars = MAX_CHUNK_TOKENS * TOKEN_ESTIMATION_RATIO
        overlap_chars = CHUNK_OVERLAP_TOKENS * TOKEN_ESTIMATION_RATIO

        start = 0
        chunk_index = 0

        while start < len(content):
            # Determine end of this chunk
            end = min(start + max_chars, len(content))

            # If not the last chunk, try to find a sentence boundary
            if end < len(content):
                sentence_end = self._find_sentence_boundary(content, start, end)
                if sentence_end > start:
                    end = sentence_end + 1

            chunk_content = content[start:end].strip()
            chunk_title = f"{title} (Part {chunk_index + 1})" if chunk_index > 0 else title

            if chunk_content:
                chunks.append((level, chunk_title, chunk_content))
                chunk_index += 1

            # Break if this was the final chunk (end reached end of content)
            if end >= len(content):
                break

            # Move start position with overlap
            next_start = end - overlap_chars

            # Prevent infinite loop: if next_start doesn't advance, break
            if next_start <= start:
                break

            start = next_start
            if start < 0:
                start = 0

        return chunks

    def _find_sentence_boundary(self, text: str, start: int, end: int) -> int:
        """Find a sentence boundary within the given range.
        
        Looks for sentence-ending punctuation (. ! ?) followed by space or end.
        
        Args:
            text: Text to search.
            start: Start index.
            end: End index.
            
        Returns:
            Index of sentence boundary, or start if none found.
        """
        # Search backwards from end for sentence boundary
        search_range = text[start:end]

        # Pattern for sentence ending: . ! ? followed by space or end
        sentence_pattern = re.compile(r"[.!?]\s")

        matches = list(sentence_pattern.finditer(search_range))

        if matches:
            # Return the last match position (closest to end)
            last_match = matches[-1]
            return start + last_match.end() - 1  # Position before the space

        # No sentence boundary found, return original end
        return end - 1

    def _merge_small_sections(
        self, sections: List[Tuple[int, str, str]]
    ) -> List[Tuple[int, str, str]]:
        """Merge very small sections with their parent or neighbor.
        
        Args:
            sections: List of (level, title, content) tuples.
            
        Returns:
            List of merged sections.
        """
        if not sections:
            return sections

        merged = []
        i = 0

        while i < len(sections):
            level, title, content = sections[i]
            token_count = self._estimate_tokens(content)

            # If section is very small and not the last one, try to merge with next
            if token_count < MIN_CHUNK_TOKENS and i + 1 < len(sections):
                next_level, next_title, next_content = sections[i + 1]

                # Merge if next section is at same or lower level
                if next_level >= level:
                    merged_title = f"{title} / {next_title}"
                    merged_content = f"{content}\n\n{next_content}"
                    merged.append((level, merged_title, merged_content))
                    i += 2  # Skip the next section since we merged it
                    continue

            merged.append((level, title, content))
            i += 1

        return merged

    def _create_chunks(
        self,
        sections: List[Tuple[int, str, str]],
        metadata: DocumentMetadata,
        document_id: str,
    ) -> List[DocumentChunk]:
        """Create DocumentChunk objects from sections.
        
        Args:
            sections: List of (level, title, content) tuples.
            metadata: Parent document metadata to inherit.
            document_id: Parent document ID.
            
        Returns:
            List of DocumentChunk objects.
        """
        chunks = []

        for chunk_index, (level, title, content) in enumerate(sections):
            chunk_id = f"{document_id}-{chunk_index}"
            token_count = self._estimate_tokens(content)

            chunk = DocumentChunk(
                chunk_id=chunk_id,
                document_id=document_id,
                chunk_index=chunk_index,
                section_title=title,
                heading_level=level,
                chunk_text=content,
                token_count=token_count,
                metadata=metadata,  # Inherit all metadata from parent
                embedding=None,  # Will be added in future phase
            )

            chunks.append(chunk)

        return chunks
