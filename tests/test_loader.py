"""Unit tests for KnowledgeBaseLoader."""

import pytest
from pathlib import Path
import tempfile
import shutil

from app.ingestion.loader import KnowledgeBaseLoader


class TestKnowledgeBaseLoader:
    """Test suite for KnowledgeBaseLoader class."""

    def test_initialization_with_valid_directory(self):
        """Test that loader initializes successfully with a valid directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            loader = KnowledgeBaseLoader(tmpdir)
            assert loader.knowledge_base_root == Path(tmpdir)

    def test_initialization_with_nonexistent_directory(self):
        """Test that initialization raises FileNotFoundError for non-existent directory."""
        with pytest.raises(FileNotFoundError) as exc_info:
            KnowledgeBaseLoader("/nonexistent/path")
        assert "does not exist" in str(exc_info.value)

    def test_initialization_with_file_instead_of_directory(self):
        """Test that initialization raises NotADirectoryError when path is a file."""
        with tempfile.NamedTemporaryFile() as tmpfile:
            with pytest.raises(NotADirectoryError) as exc_info:
                KnowledgeBaseLoader(tmpfile.name)
            assert "not a directory" in str(exc_info.value)

    def test_recursive_discovery_of_adoc_files(self):
        """Test that loader recursively discovers all .adoc files in subdirectories."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            
            # Create directory structure
            (tmpdir_path / "subdir1").mkdir()
            (tmpdir_path / "subdir2").mkdir()
            (tmpdir_path / "subdir1" / "nested").mkdir()
            
            # Create .adoc files
            (tmpdir_path / "root.adoc").write_text("content")
            (tmpdir_path / "subdir1" / "file1.adoc").write_text("content")
            (tmpdir_path / "subdir2" / "file2.adoc").write_text("content")
            (tmpdir_path / "subdir1" / "nested" / "file3.adoc").write_text("content")
            
            # Create non-.adoc files (should be ignored)
            (tmpdir_path / "readme.md").write_text("content")
            (tmpdir_path / "subdir1" / "notes.txt").write_text("content")
            
            loader = KnowledgeBaseLoader(tmpdir)
            documents = loader.discover_documents()
            
            # Should find only .adoc files
            assert len(documents) == 4
            assert all(doc.suffix == ".adoc" for doc in documents)
            
            # Verify all expected files are found
            file_names = {doc.name for doc in documents}
            assert file_names == {"root.adoc", "file1.adoc", "file2.adoc", "file3.adoc"}

    def test_ignores_non_adoc_files(self):
        """Test that loader ignores files without .adoc extension."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            
            # Create various file types
            (tmpdir_path / "document.adoc").write_text("content")
            (tmpdir_path / "readme.md").write_text("content")
            (tmpdir_path / "notes.txt").write_text("content")
            (tmpdir_path / "data.json").write_text("{}")
            (tmpdir_path / "config.yaml").write_text("config")
            
            loader = KnowledgeBaseLoader(tmpdir)
            documents = loader.discover_documents()
            
            # Should only find the .adoc file
            assert len(documents) == 1
            assert documents[0].name == "document.adoc"

    def test_deterministic_alphabetical_ordering(self):
        """Test that discovered files are returned in alphabetical order."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            
            # Create files in non-alphabetical order
            (tmpdir_path / "zulu.adoc").write_text("content")
            (tmpdir_path / "alpha.adoc").write_text("content")
            (tmpdir_path / "charlie.adoc").write_text("content")
            (tmpdir_path / "bravo.adoc").write_text("content")
            
            loader = KnowledgeBaseLoader(tmpdir)
            documents = loader.discover_documents()
            
            # Verify alphabetical ordering
            assert documents[0].name == "alpha.adoc"
            assert documents[1].name == "bravo.adoc"
            assert documents[2].name == "charlie.adoc"
            assert documents[3].name == "zulu.adoc"

    def test_empty_directory_returns_empty_list(self):
        """Test that loader returns empty list for directory with no .adoc files."""
        with tempfile.TemporaryDirectory() as tmpdir:
            loader = KnowledgeBaseLoader(tmpdir)
            documents = loader.discover_documents()
            
            assert documents == []

    def test_discovery_with_path_object(self):
        """Test that loader works with Path object as input."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            (tmpdir_path / "test.adoc").write_text("content")
            
            loader = KnowledgeBaseLoader(tmpdir_path)
            documents = loader.discover_documents()
            
            assert len(documents) == 1
            assert documents[0].name == "test.adoc"

    def test_discovery_with_string_path(self):
        """Test that loader works with string path as input."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            (tmpdir_path / "test.adoc").write_text("content")
            
            loader = KnowledgeBaseLoader(tmpdir)  # Pass Path object
            documents = loader.discover_documents()
            
            assert len(documents) == 1
            assert documents[0].name == "test.adoc"
