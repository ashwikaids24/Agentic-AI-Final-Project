"""
PDF Processor using PyPDF and LangChain text splitters.
Extracts text with page numbers, section headings, and circular dates.
"""

import hashlib
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


DATE_PATTERNS = [
    r"(?:Date|Dated|Circular\s*Date|Effective\s*Date)\s*[:\-]?\s*(\d{1,2}\s+[A-Za-z]+\s+\d{4})",
    r"(?:Date|Dated|Circular\s*Date|Effective\s*Date)\s*[:\-]?\s*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})",
    r"(\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}\b)",
    r"(\b\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4}\b)",
]

CATEGORY_KEYWORDS = {
    "Attendance": ("attendance", "absent", "condonation", "detention"),
    "Examinations": ("examination", "exam", "revaluation", "hall ticket", "supplementary"),
    "Library": ("library", "borrow", "overdue", "periodical", "book"),
    "Scholarships": ("scholarship", "stipend", "tuition fee waiver", "financial aid"),
}


class PDFProcessor:
    """Extracts page-aware chunks and metadata from college policy PDFs."""

    def __init__(self, chunk_size: int = 700, chunk_overlap: int = 120):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    @staticmethod
    def compute_doc_id(filename: str) -> str:
        clean = re.sub(r"[^a-zA-Z0-9_-]", "_", filename)
        digest = hashlib.md5(filename.encode("utf-8")).hexdigest()[:8]
        return f"{clean}_{digest}"

    @staticmethod
    def extract_date(text: str) -> str:
        for pat in DATE_PATTERNS:
            m = re.search(pat, text, re.IGNORECASE)
            if m:
                return m.group(1).strip()
        return ""

    @staticmethod
    def detect_section(text: str) -> str:
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if re.match(r"^(Section|Rule|Clause|Article|Chapter|\d+\.)\s+", stripped, re.IGNORECASE):
                return stripped[:90]
            if stripped.isupper() and 4 <= len(stripped) <= 80:
                return stripped[:90]
        return "General Policy"

    @staticmethod
    def detect_category(filename: str, text: str) -> str:
        searchable = f"{filename} {text}".lower()
        scores = {
            category: sum(searchable.count(keyword) for keyword in keywords)
            for category, keywords in CATEGORY_KEYWORDS.items()
        }
        category, score = max(scores.items(), key=lambda item: item[1])
        return category if score else "Other"

    def process_pdf(self, file_path: Path, filename: str) -> Tuple[List[Document], Dict[str, Any]]:
        """Extract text page-by-page from a PDF and return LangChain Documents + metadata."""
        reader = PdfReader(str(file_path))
        doc_id = self.compute_doc_id(filename)
        num_pages = len(reader.pages)

        full_first_page = ""
        all_chunks: List[Document] = []

        for page_idx, page in enumerate(reader.pages, start=1):
            raw_text = page.extract_text() or ""
            cleaned = re.sub(r"[ \t]+", " ", raw_text).strip()
            if not cleaned:
                continue
            if page_idx == 1:
                full_first_page = cleaned

            doc_date = self.extract_date(cleaned) or self.extract_date(full_first_page)
            category = self.detect_category(filename, cleaned)
            page_chunks = self.splitter.split_text(cleaned)

            for chunk_idx, chunk_text in enumerate(page_chunks):
                section = self.detect_section(chunk_text)
                all_chunks.append(
                    Document(
                        page_content=chunk_text,
                        metadata={
                            "doc_id": doc_id,
                            "document_name": filename,
                            "page_number": page_idx,
                            "chunk_index": chunk_idx,
                            "section": section,
                            "doc_date": doc_date,
                            "category": category,
                        },
                    )
                )

        doc_date_overall = self.extract_date(full_first_page)
        if not all_chunks:
            raise ValueError(
                f"No extractable text was found in {filename}. Scanned PDFs require OCR before indexing."
            )
        meta = {
            "doc_id": doc_id,
            "filename": filename,
            "num_pages": num_pages,
            "num_chunks": len(all_chunks),
            "doc_date": doc_date_overall,
            "category": self.detect_category(filename, full_first_page),
        }
        return all_chunks, meta
