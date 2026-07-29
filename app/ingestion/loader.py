"""Recursive knowledge base loader for discovering AsciiDoc files."""

import logging
from pathlib import Path
from typing import List

logger = logging.getLogger(__name__)


class KnowledgeBaseLoader:
    """Loads and discovers AsciiDoc files from a knowledge base directory.
    
    This class is responsible only for file discovery - it does not parse
    or read the contents of the files. It recursively searches for .adoc files
    and returns them in a deterministic (alphabetically sorted) order.
    """

    def __init__(self, knowledge_base_root: Path | str):
        """Initialize the loader with a knowledge base root directory.
        
        Args:
            knowledge_base_root: Path to the root directory containing
                AsciiDoc documents. Can be a Path object or string.
                
        Raises:
            FileNotFoundError: If the knowledge base directory does not exist.
            NotADirectoryError: If the path exists but is not a directory.
        """
        self.knowledge_base_root = Path(knowledge_base_root)
        
        if not self.knowledge_base_root.exists():
            raise FileNotFoundError(
                f"Knowledge base directory does not exist: {self.knowledge_base_root}"
            )
        
        if not self.knowledge_base_root.is_dir():
            raise NotADirectoryError(
                f"Knowledge base path is not a directory: {self.knowledge_base_root}"
            )
        
        logger.info(f"Initialized KnowledgeBaseLoader with root: {self.knowledge_base_root}")

    def discover_documents(self) -> List[Path]:
        """Recursively discover all .adoc files in the knowledge base.
        
        This method searches recursively through the knowledge base directory
        and all subdirectories, returning only files with the .adoc extension.
        The results are sorted alphabetically to ensure deterministic ordering.
        
        Returns:
            A sorted list of Path objects pointing to discovered .adoc files.
            
        Example:
            >>> loader = KnowledgeBaseLoader("/path/to/knowledge-base")
            >>> documents = loader.discover_documents()
            >>> print(len(documents))
            12
        """
        logger.debug(f"Starting recursive discovery in: {self.knowledge_base_root}")
        
        # Use rglob for recursive search
        all_adoc_files = list(self.knowledge_base_root.rglob("*.adoc"))
        
        # Sort alphabetically for deterministic ordering
        sorted_files = sorted(all_adoc_files)
        
        logger.info(
            f"Discovered {len(sorted_files)} .adoc files in {self.knowledge_base_root}"
        )
        
        return sorted_files
