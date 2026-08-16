"""
Document Loader and Boilerplate Stripper for RAG (Retrieval-Augmented Generation) Ingestion Pipeline.

This module provides a document loading interface focused exclusively on PDF document processing.
It parses and cleans PDF files prior to chunking and embedding, preventing clutter
(such as repeated headers, footers, page numbers, and confidentiality disclaimers) from degrading vector store indexing quality.

Supported File Format:
    - Portable Document Format (.pdf):
        * Primary processing via `pdfplumber` to isolate structural tables and preserve column layouts.
        * Secondary fallback via `pypdf` for fast text extraction when `pdfplumber` is unavailable or fails.

Key Clean-up Features:
    - Frequency-based inter-page header/footer detection for multi-page PDFs.
    - Regex pattern matching for standard page numbering and confidentiality disclaimers.
    - Markdown table formatting for tabular PDF content.
"""

import os
import re
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional

# Optional import for advanced layout-aware PDF parsing and table detection
try:
    import pdfplumber
except ImportError:
    pdfplumber = None

# Optional import for fallback lightweight PDF text extraction
try:
    import pypdf
except ImportError:
    pypdf = None


@dataclass
class Document:
    """
    Data model representing a standardized ingested document.

    Attributes:
        text (str): The clean, processed body text extracted from the file.
        metadata (Dict[str, Any]): Arbitrary key-value pairs containing file provenance
                                   (e.g., file_name, file_type, source, page_count).
    """
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)


class DocumentLoader:
    """
    Dedicated loader and cleaner for RAG ingestion pipeline supporting PDF files.
    """

    def __init__(self, strip_headers_footers: bool = True):
        """
        Initialize the DocumentLoader.

        Args:
            strip_headers_footers (bool): Enables automatic detection and stripping of repeating
                                          headers, footers, and page numbers across multi-page PDFs.
                                          Defaults to True.
        """
        self.strip_headers_footers = strip_headers_footers

    def load_document(self, file_path: str) -> Document:
        """
        Load a PDF file from the filesystem and return a clean Document object.

        Args:
            file_path (str): Absolute or relative path to the target PDF document.

        Returns:
            Document: A populated Document dataclass with normalized text and extracted metadata.

        Raises:
            FileNotFoundError: If the specified file_path does not exist on disk.
            ValueError: If the file is not a PDF file (.pdf).
        """
        # Validate that the file exists on the filesystem before attempting to read
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        # Extract lowercased file extension for validation
        ext = os.path.splitext(file_path)[1].lower()

        if ext == ".pdf":
            return self._load_pdf(file_path)
        else:
            raise ValueError(f"Unsupported file format: {ext}. Only PDF files (.pdf) are supported.")

    # =========================================================================
    # PDF Processing
    # =========================================================================

    def _load_pdf(self, file_path: str) -> Document:
        """
        Extract clean text from a PDF file while handling tables, multi-column layouts, and boilerplate.

        Uses `pdfplumber` as the primary engine due to its precise spatial bounding box analysis.
        If `pdfplumber` is not installed or encounters a parsing error, automatically falls back to `pypdf`.

        Args:
            file_path (str): Path to the target PDF file.

        Returns:
            Document: Extracted text and associated metadata dictionary.
        """
        raw_pages: List[str] = []
        page_count = 0

        # Attempt primary extraction with pdfplumber
        if pdfplumber is not None:
            try:
                with pdfplumber.open(file_path) as pdf:
                    page_count = len(pdf.pages)
                    for page in pdf.pages:
                        # Extract text and tables while avoiding text duplication
                        page_text = self._extract_pdfplumber_page(page)
                        raw_pages.append(page_text)
            except Exception as e:
                # Log warning and reset raw_pages to trigger pypdf fallback
                print(f"[Warning] pdfplumber failed for {file_path}: {e}. Falling back to pypdf.")
                raw_pages = []

        # Secondary fallback: Use pypdf if pdfplumber was unavailable or threw an exception
        if not raw_pages and pypdf is not None:
            reader = pypdf.PdfReader(file_path)
            page_count = len(reader.pages)
            for page in reader.pages:
                text = page.extract_text() or ""
                raw_pages.append(text)

        # Apply boilerplate filters (header/footer frequency analysis & page number patterns)
        cleaned_pages = self._clean_pdf_pages(raw_pages)
        
        # Combine pages into a single document string, separated by double newlines
        full_text = "\n\n".join(cleaned_pages).strip()

        return Document(
            text=full_text,
            metadata={
                "source": file_path,
                "file_name": os.path.basename(file_path),
                "file_type": "pdf",
                "page_count": page_count,
            }
        )

    def _extract_pdfplumber_page(self, page) -> str:
        """
        Extract non-table text and structured tables from a single pdfplumber page.

        To prevent garbling table contents with free text, spatial bounding boxes (`bbox`) of detected
        tables are calculated first. Non-table text is then extracted separately using layout filtering.
        Tables are subsequently appended as formatted Markdown tables.

        Args:
            page (pdfplumber.page.Page): The pdfplumber page object.

        Returns:
            str: Combined page text including extracted Markdown tables.
        """
        # Step 1: Locate all table bounding boxes on the page (x0, top, x1, bottom)
        tables = page.find_tables()
        table_bboxes = [t.bbox for t in tables]

        # Step 2: Define spatial filter to ignore characters residing inside table regions
        def not_in_table(obj):
            """Returns False if a layout object (character/word) falls inside any table bounding box."""
            if "x0" not in obj or "top" not in obj:
                return True
            x0, top, x1, bottom = obj["x0"], obj["top"], obj["x1"], obj["bottom"]
            for tx0, ttop, tx1, tbottom in table_bboxes:
                # Check bounding box inclusion/overlap
                if x0 >= tx0 and x1 <= tx1 and top >= ttop and bottom <= tbottom:
                    return False
            return True

        # Step 3: Extract layout-aware text outside of table areas
        filtered_page = page.filter(not_in_table)
        text = filtered_page.extract_text(layout=True) or filtered_page.extract_text() or ""

        # Step 4: Extract tables explicitly and convert them into clean Markdown table representations
        table_texts = []
        for table in page.extract_tables():
            md_table = self._format_table_as_markdown(table)
            if md_table:
                table_texts.append(md_table)

        # Step 5: Append formatted Markdown tables to the end of the page body
        if table_texts:
            text = text + "\n\n" + "\n\n".join(table_texts)

        return text

    def _format_table_as_markdown(self, table: List[List[Optional[str]]]) -> str:
        """
        Convert a raw 2D grid matrix of extracted cell strings into a Markdown formatted table.

        Args:
            table (List[List[Optional[str]]]): 2D matrix of table cells extracted by pdfplumber.

        Returns:
            str: Valid Markdown table string, or empty string if the table is empty.
        """
        if not table:
            return ""
        
        # Clean cell text: strip whitespace, substitute internal newlines with spaces
        cleaned_rows = []
        for row in table:
            if not row:
                continue
            cleaned_row = [str(cell).replace("\n", " ").strip() if cell else "" for cell in row]
            # Retain row only if at least one cell contains non-empty text
            if any(cleaned_row):
                cleaned_rows.append(cleaned_row)

        if not cleaned_rows:
            return ""

        # First row is treated as header
        headers = cleaned_rows[0]
        # Create standard Markdown column divider (e.g., | --- | --- |)
        divider = ["---"] * len(headers)
        
        md_lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(divider) + " |"
        ]
        
        # Format data rows, padding missing cells to match header column count
        for row in cleaned_rows[1:]:
            row_padded = row + [""] * (len(headers) - len(row))
            md_lines.append("| " + " | ".join(row_padded[:len(headers)]) + " |")

        return "\n".join(md_lines)

    def _clean_pdf_pages(self, pages: List[str]) -> List[str]:
        """
        Identify and remove repetitive headers, footers, page numbers, and confidentiality disclaimers.

        Uses a two-phase cleanup approach:
        1. Line-level regex matching for common page numbers and static boilerplate strings.
        2. Cross-page frequency counting to detect identical top (header) and bottom (footer) lines.

        Args:
            pages (List[str]): List of raw page strings extracted from PDF.

        Returns:
            List[str]: List of cleaned page strings.
        """
        if not pages:
            return []

        # Common regular expression patterns matching headers/footers/page indicators
        page_num_patterns = [
            r".*?\bPage\s+\d+(\s+of\s+\d+)?\b.*$",  # Matches "Page X" or "Page X of Y"
            r"^\s*\d+\s*/\s*\d+\s*$",                # Matches "1 / 10"
            r"^\s*-\s*\d+\s*-\s*$",                  # Matches "- 5 -"
            r"^\s*\d+\s*$",                          # Matches standalone digits on a line
            r".*?\bInternal Distribution Only\b.*",   # Common enterprise disclaimers
            r".*?\bCONFIDENTIAL REPORT\b.*"          # Common legal notices
        ]

        # Phase 1: Filter out lines matching explicit boilerplate regex patterns
        cleaned_pages_lines = []
        for page_text in pages:
            lines = [line.rstrip() for line in page_text.splitlines()]
            filtered_lines = []
            
            for line in lines:
                is_boilerplate = any(re.match(pattern, line, re.IGNORECASE) for pattern in page_num_patterns)
                if not is_boilerplate:
                    filtered_lines.append(line)

            cleaned_pages_lines.append(filtered_lines)

        # Phase 2: Inter-page frequency analysis for header/footer detection across multi-page documents
        if self.strip_headers_footers and len(cleaned_pages_lines) > 1:
            first_lines_freq: Dict[str, int] = {}
            last_lines_freq: Dict[str, int] = {}

            # Count occurrences of identical first and last non-empty lines on each page
            for lines in cleaned_pages_lines:
                if lines:
                    first_line = lines[0].strip()
                    last_line = lines[-1].strip()
                    if first_line:
                        first_lines_freq[first_line] = first_lines_freq.get(first_line, 0) + 1
                    if last_line:
                        last_lines_freq[last_line] = last_lines_freq.get(last_line, 0) + 1

            # Set frequency threshold (line must appear on >= 50% of pages, minimum 2 pages)
            threshold = max(2, len(cleaned_pages_lines) * 0.5)
            common_headers = {line for line, count in first_lines_freq.items() if count >= threshold}
            common_footers = {line for line, count in last_lines_freq.items() if count >= threshold}

            # Trim identified common headers and footers from pages
            final_pages = []
            for lines in cleaned_pages_lines:
                if lines and lines[0].strip() in common_headers:
                    lines = lines[1:]
                if lines and lines[-1].strip() in common_footers:
                    lines = lines[:-1]
                final_pages.append(self._normalize_text("\n".join(lines)))
            return final_pages

        return [self._normalize_text("\n".join(lines)) for lines in cleaned_pages_lines]

    # =========================================================================
    # Utilities
    # =========================================================================

    def _normalize_text(self, text: str) -> str:
        """
        Clean up text formatting: replace non-breaking spaces, standardize line breaks,
        collapse multiple horizontal spaces, and cap consecutive blank lines at one.

        Args:
            text (str): Raw input string.

        Returns:
            str: Standardized, clean output string.
        """
        # Replace non-breaking spaces (\xa0) and normalize Windows line endings (\r\n -> \n)
        text = text.replace("\xa0", " ").replace("\r\n", "\n")
        
        # Collapse multiple horizontal tabs/spaces per line into a single space and strip trailing spaces
        lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]

        # Collapse consecutive blank lines so that at most one empty line exists between paragraphs
        cleaned_lines = []
        blank_count = 0
        for line in lines:
            if not line:
                blank_count += 1
                if blank_count <= 1:
                    cleaned_lines.append("")
            else:
                blank_count = 0
                cleaned_lines.append(line)

        return "\n".join(cleaned_lines).strip()
