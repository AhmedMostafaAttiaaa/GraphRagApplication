"""
ingestion/parsers.py — File parsers for MD, CSV, PDF, TXT
"""

import re
import csv
import io
import os
from pathlib import Path
from typing import Any
from loguru import logger
import chardet


# ─── Base result dataclass ────────────────────────────────────────────────
class ParsedDocument:
    def __init__(self, doc_id: str, filename: str, file_type: str,
                 content: str, metadata: dict, sections: list[dict]):
        self.doc_id = doc_id
        self.filename = filename
        self.file_type = file_type
        self.content = content          # full plain text
        self.metadata = metadata        # {size, word_count, ...}
        self.sections = sections        # [{title, content}, ...]

    def to_dict(self) -> dict:
        return {
            "doc_id": self.doc_id,
            "filename": self.filename,
            "file_type": self.file_type,
            "content": self.content,
            "metadata": self.metadata,
            "sections": self.sections,
        }


# ─── Markdown Parser ──────────────────────────────────────────────────────
class MarkdownParser:
    def parse(self, file_path: str, doc_id: str) -> ParsedDocument:
        path = Path(file_path)
        raw = path.read_text(encoding="utf-8", errors="replace")

        sections = self._split_by_headers(raw)
        plain = self._strip_markdown(raw)

        metadata = {
            "word_count": len(plain.split()),
            "section_count": len(sections),
            "file_size": path.stat().st_size,
        }

        return ParsedDocument(
            doc_id=doc_id,
            filename=path.name,
            file_type="md",
            content=plain,
            metadata=metadata,
            sections=sections,
        )

    def _split_by_headers(self, text: str) -> list[dict]:
        lines = text.split("\n")
        sections = []
        current_title = "Introduction"
        current_lines: list[str] = []

        for line in lines:
            m = re.match(r"^(#{1,6})\s+(.*)", line)
            if m:
                if current_lines:
                    sections.append({
                        "title": current_title,
                        "content": "\n".join(current_lines).strip(),
                    })
                current_title = m.group(2).strip()
                current_lines = []
            else:
                current_lines.append(line)

        if current_lines:
            sections.append({"title": current_title,
                              "content": "\n".join(current_lines).strip()})
        return [s for s in sections if s["content"]]

    def _strip_markdown(self, text: str) -> str:
        # Remove code blocks
        text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
        text = re.sub(r"`[^`]+`", "", text)
        # Remove links/images
        text = re.sub(r"!\[.*?\]\(.*?\)", "", text)
        text = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", text)
        # Remove HTML tags
        text = re.sub(r"<[^>]+>", "", text)
        # Remove formatting characters
        text = re.sub(r"[*_~#>|-]", "", text)
        # Collapse whitespace
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()


# ─── CSV Parser ───────────────────────────────────────────────────────────
class CSVParser:
    def parse(self, file_path: str, doc_id: str) -> ParsedDocument:
        path = Path(file_path)

        # Detect encoding
        raw_bytes = path.read_bytes()
        detected = chardet.detect(raw_bytes)
        encoding = detected.get("encoding") or "utf-8"

        content_str = raw_bytes.decode(encoding, errors="replace")

        # Detect delimiter
        dialect = csv.Sniffer().sniff(content_str[:4096], delimiters=",;\t|")
        reader = csv.DictReader(io.StringIO(content_str), dialect=dialect)

        rows = list(reader)
        headers = reader.fieldnames or []

        # Convert rows to human-readable sentences for the RAG
        sentences = []
        for i, row in enumerate(rows):
            parts = [f"{k}: {v}" for k, v in row.items() if v and str(v).strip()]
            if parts:
                sentences.append("Row {}: {}".format(i + 1, ", ".join(parts)))

        plain = "\n".join(sentences)

        # Sections = one per column for schema understanding
        sections = [{"title": "Schema",
                     "content": "Columns: " + ", ".join(str(h) for h in headers)}]
        if plain:
            sections.append({"title": "Data", "content": plain})

        metadata = {
            "row_count": len(rows),
            "column_count": len(headers),
            "headers": list(headers),
            "file_size": path.stat().st_size,
            "encoding": encoding,
        }

        return ParsedDocument(
            doc_id=doc_id,
            filename=path.name,
            file_type="csv",
            content=plain,
            metadata=metadata,
            sections=sections,
        )


# ─── PDF Parser ───────────────────────────────────────────────────────────
class PDFParser:
    def parse(self, file_path: str, doc_id: str) -> ParsedDocument:
        try:
            import fitz  # PyMuPDF
        except ImportError:
            raise ImportError("PyMuPDF not installed. Run: pip install pymupdf")

        path = Path(file_path)
        doc = fitz.open(str(path))

        pages_text = []
        sections = []

        for page_num, page in enumerate(doc, start=1):
            text = page.get_text("text")
            if text.strip():
                pages_text.append(text)
                sections.append({
                    "title": f"Page {page_num}",
                    "content": text.strip(),
                })

        doc.close()
        plain = "\n\n".join(pages_text)

        metadata = {
            "page_count": len(pages_text),
            "word_count": len(plain.split()),
            "file_size": path.stat().st_size,
        }

        return ParsedDocument(
            doc_id=doc_id,
            filename=path.name,
            file_type="pdf",
            content=plain,
            metadata=metadata,
            sections=sections,
        )


# ─── Plain Text Parser ────────────────────────────────────────────────────
class TextParser:
    def parse(self, file_path: str, doc_id: str) -> ParsedDocument:
        path = Path(file_path)
        raw_bytes = path.read_bytes()
        detected = chardet.detect(raw_bytes)
        encoding = detected.get("encoding") or "utf-8"
        plain = raw_bytes.decode(encoding, errors="replace")

        # Split into rough sections by double newline
        blocks = [b.strip() for b in re.split(r"\n{2,}", plain) if b.strip()]
        sections = [{"title": f"Block {i+1}", "content": b}
                    for i, b in enumerate(blocks)]

        metadata = {
            "word_count": len(plain.split()),
            "block_count": len(sections),
            "file_size": path.stat().st_size,
            "encoding": encoding,
        }

        return ParsedDocument(
            doc_id=doc_id,
            filename=path.name,
            file_type="txt",
            content=plain,
            metadata=metadata,
            sections=sections,
        )


# ─── Router ───────────────────────────────────────────────────────────────
class DocumentParser:
    def __init__(self):
        self._parsers = {
            ".md": MarkdownParser(),
            ".csv": CSVParser(),
            ".pdf": PDFParser(),
            ".txt": TextParser(),
        }

    def parse(self, file_path: str, doc_id: str) -> ParsedDocument:
        ext = Path(file_path).suffix.lower()
        parser = self._parsers.get(ext)
        if not parser:
            raise ValueError(f"Unsupported file type: {ext}")
        logger.info(f"Parsing {file_path} as {ext}")
        return parser.parse(file_path, doc_id)
