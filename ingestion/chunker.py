"""
Document Chunking Module for RAG (Retrieval-Augmented Generation) Ingestion Pipeline.

This module provides text splitting and chunking capabilities designed to convert full-length
`Document` instances into semantic `DocumentChunk` objects suitable for embedding and retrieval.

Key Features:
    - Recursive structural splitting hierarchy (\n\n, \n, sentence boundaries, word boundaries).
    - Preserves Markdown tables and logical paragraphs intact where possible.
    - Configurable chunk size and chunk overlap.
    - Enriches chunk metadata with chunk provenance (chunk index, parent source, estimated tokens).
"""

import re
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional

try:
    from ingestion.document_loader import Document
except ImportError:
    # Standalone or fallback import
    from document_loader import Document


@dataclass
class DocumentChunk:
    """
    Data model representing an individual chunk of a document.

    Attributes:
        chunk_id (str): Unique string identifier for the chunk.
        text (str): The body text of the chunk.
        metadata (Dict[str, Any]): Key-value metadata inheriting provenance from the parent document
                                   and adding chunk-specific fields (e.g. chunk_index, token_est).
    """
    chunk_id: str
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)


class TextChunker:
    """
    Recursive text chunker for breaking down long document texts into overlapping semantic chunks.
    """

    def __init__(
        self,
        chunk_size: int = 800,
        chunk_overlap: int = 150,
        separators: Optional[List[str]] = None
    ):
        """
        Initialize the TextChunker.

        Args:
            chunk_size (int): Target maximum character length for each chunk. Defaults to 800.
            chunk_overlap (int): Number of overlapping characters between consecutive chunks.
                                 Defaults to 150. Must be strictly smaller than chunk_size.
            separators (Optional[List[str]]): Ordered hierarchy of delimiter strings to attempt
                                               when splitting text.
        """
        if chunk_overlap >= chunk_size:
            raise ValueError(f"chunk_overlap ({chunk_overlap}) must be strictly less than chunk_size ({chunk_size}).")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or [
            "\n\n",       # Paragraph / section breaks & Markdown block boundaries
            "\n",         # Line breaks
            ". ",         # Sentence boundaries
            "? ",
            "! ",
            "; ",
            " ",          # Word boundaries
            ""            # Character level fallback
        ]

    def split_document(self, document: Document) -> List[DocumentChunk]:
        """
        Split a single Document instance into a list of DocumentChunk objects.

        Args:
            document (Document): The input Document object containing text and metadata.

        Returns:
            List[DocumentChunk]: List of generated DocumentChunk objects with updated metadata.
        """
        raw_chunks = self._recursive_split(document.text, self.separators)
        merged_chunks = self._merge_and_overlap_splits(raw_chunks)

        parent_source = document.metadata.get("source", "doc")
        file_name = document.metadata.get("file_name", "document")
        # Clean file name base for chunk ID generation
        base_name = file_name.rsplit(".", 1)[0] if "." in file_name else file_name

        document_chunks: List[DocumentChunk] = []
        for idx, chunk_text in enumerate(merged_chunks):
            chunk_id = f"{base_name}_chunk_{idx}"
            
            # Combine parent metadata with chunk-level metadata
            chunk_meta = dict(document.metadata)
            chunk_meta.update({
                "chunk_id": chunk_id,
                "chunk_index": idx,
                "total_chunks": len(merged_chunks),
                "char_length": len(chunk_text),
                "word_count": len(chunk_text.split()),
                "token_est": self._estimate_tokens(chunk_text),
            })

            document_chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    text=chunk_text,
                    metadata=chunk_meta
                )
            )

        return document_chunks

    def split_documents(self, documents: List[Document]) -> List[DocumentChunk]:
        """
        Split a list of Document objects into a consolidated list of DocumentChunk objects.

        Args:
            documents (List[Document]): Input list of Document objects.

        Returns:
            List[DocumentChunk]: Combined list of DocumentChunk objects across all documents.
        """
        all_chunks: List[DocumentChunk] = []
        for doc in documents:
            all_chunks.extend(self.split_document(doc))
        return all_chunks

    # =========================================================================
    # Internal Recursive Splitting Logic
    # =========================================================================

    def _recursive_split(self, text: str, separators: List[str]) -> List[str]:
        """
        Recursively split text using the first separator that successfully partitions it.

        Args:
            text (str): Input text string.
            separators (List[str]): Remaining candidate separators.

        Returns:
            List[str]: List of small atomic text splits.
        """
        text = text.strip()
        if not text:
            return []

        # If text is already within chunk size limit, no further splitting needed
        if len(text) <= self.chunk_size:
            return [text]

        # Determine which separator to use
        chosen_sep = ""
        new_separators = []

        for i, sep in enumerate(separators):
            if sep == "":
                chosen_sep = ""
                new_separators = []
                break
            if sep in text:
                chosen_sep = sep
                new_separators = separators[i + 1:]
                break

        # Split text by chosen separator
        if chosen_sep != "":
            splits = text.split(chosen_sep)
        else:
            # Fallback to character-by-character chunking
            splits = list(text)

        final_splits: List[str] = []
        for split in splits:
            split_str = split if chosen_sep == "" else split + (chosen_sep if chosen_sep != "\n\n" else "")
            split_str = split_str.strip() if chosen_sep != "" else split_str
            if not split_str:
                continue

            if len(split_str) <= self.chunk_size:
                final_splits.append(split_str)
            else:
                # Recursively split large sub-segments using remaining separators
                if new_separators:
                    sub_splits = self._recursive_split(split_str, new_separators)
                    final_splits.extend(sub_splits)
                else:
                    # Character slice fallback
                    for start in range(0, len(split_str), self.chunk_size):
                        final_splits.append(split_str[start:start + self.chunk_size])

        return final_splits

    def _merge_and_overlap_splits(self, splits: List[str]) -> List[str]:
        """
        Combine atomic splits into chunks up to `chunk_size` characters,
        applying `chunk_overlap` between consecutive chunks.

        Args:
            splits (List[str]): Atomic text splits.

        Returns:
            List[str]: Merged text chunks with overlap applied.
        """
        if not splits:
            return []

        chunks: List[str] = []
        current_doc: List[str] = []
        current_len = 0

        for split in splits:
            split_len = len(split)

            # If adding split exceeds chunk_size, finalize current chunk
            if current_len + split_len > self.chunk_size and current_doc:
                chunk_text = "\n\n".join(current_doc).strip() if "\n\n" in current_doc[0] else " ".join(current_doc).strip()
                chunks.append(chunk_text)

                # Backtrack to build overlap window for next chunk
                overlap_doc: List[str] = []
                overlap_len = 0
                for item in reversed(current_doc):
                    if overlap_len + len(item) <= self.chunk_overlap:
                        overlap_doc.insert(0, item)
                        overlap_len += len(item)
                    else:
                        break

                current_doc = overlap_doc
                current_len = overlap_len

            current_doc.append(split)
            current_len += split_len

        # Append remaining text
        if current_doc:
            chunk_text = "\n\n".join(current_doc).strip() if "\n\n" in current_doc[0] else " ".join(current_doc).strip()
            # Avoid duplicate if same as last chunk
            if not chunks or chunks[-1] != chunk_text:
                chunks.append(chunk_text)

        return chunks

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        """
        Estimate token count based on standard ~4 characters per token heuristic.

        Args:
            text (str): Input text string.

        Returns:
            int: Estimated number of tokens.
        """
        return max(1, len(text) // 4)
