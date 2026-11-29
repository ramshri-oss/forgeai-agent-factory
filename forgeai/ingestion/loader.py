"""Load PDF, CSV, Markdown, and text documents and chunk them with source metadata."""

from __future__ import annotations

import csv
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import pdfplumber
from pypdf import PdfReader

from forgeai.schemas import DocumentInfo, DocumentInventory

SUPPORTED_EXTENSIONS = {".pdf", ".csv", ".txt", ".md", ".json"}
STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "will", "shall", "may", "can", "not", "all", "any", "have", "has", "had",
    "you", "your", "our", "their", "into", "about", "per", "such", "than",
    "must", "should", "must", "use", "used", "using", "only", "also", "when",
}


@dataclass
class RawSection:
    source_document: str
    page_or_row: str
    text: str


@dataclass
class DocumentChunk:
    chunk_id: str
    source_document: str
    page_or_row: str
    text: str


def _extract_top_keywords(text: str, limit: int = 12) -> List[str]:
    tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9_-]{2,}", text.lower())
    filtered = [t for t in tokens if t not in STOPWORDS]
    return [word for word, _ in Counter(filtered).most_common(limit)]


def _read_pdf_sections(path: Path) -> Tuple[List[RawSection], int]:
    sections: List[RawSection] = []
    # Try pdfplumber first for cleaner table/layout extraction; fall back to pypdf per page
    try:
        with pdfplumber.open(path) as pdf:
            num_pages = len(pdf.pages)
            for idx, page in enumerate(pdf.pages, start=1):
                text = page.extract_text() or ""
                tables = page.extract_tables() or []
                table_lines: List[str] = []
                for tbl in tables:
                    for row in tbl:
                        if row:
                            cells = [str(c).strip() if c is not None else "" for c in row]
                            if any(cells):
                                table_lines.append(" | ".join(cells))
                combined = text.strip()
                if table_lines:
                    tbl_str = "\n".join(table_lines)
                    if tbl_str not in combined:
                        combined = (combined + "\n\n[Table]\n" + tbl_str).strip()
                if combined:
                    sections.append(
                        RawSection(
                            source_document=path.name,
                            page_or_row=f"page {idx}",
                            text=combined,
                        )
                    )
            if sections:
                return sections, num_pages
    except Exception:
        pass

    reader = PdfReader(str(path))
    num_pages = len(reader.pages)
    for idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            sections.append(
                RawSection(
                    source_document=path.name,
                    page_or_row=f"page {idx}",
                    text=text,
                )
            )
    return sections, num_pages


def _read_csv_sections(path: Path, rows_per_section: int = 15) -> Tuple[List[RawSection], int, List[str]]:
    sections: List[RawSection] = []
    columns: List[str] = []
    rows: List[Dict[str, str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        columns = list(reader.fieldnames or [])
        for row in reader:
            rows.append({k: (v or "").strip() for k, v in row.items() if k is not None})

    for start in range(0, len(rows), rows_per_section):
        batch = rows[start : start + rows_per_section]
        lines = [f"CSV File: {path.name} | Columns: {', '.join(columns)}"]
        for offset, row in enumerate(batch, start=start + 1):
            row_repr = "; ".join(f"{col}={row.get(col, '')}" for col in columns)
            lines.append(f"Row {offset}: {row_repr}")
        end_row = start + len(batch)
        sections.append(
            RawSection(
                source_document=path.name,
                page_or_row=f"rows {start + 1}-{end_row}",
                text="\n".join(lines),
            )
        )
    return sections, len(rows), columns


def _read_text_sections(path: Path) -> Tuple[List[RawSection], int]:
    content = path.read_text(encoding="utf-8", errors="replace").strip()
    lines = content.splitlines()
    if not content:
        return [], 0
    return [RawSection(source_document=path.name, page_or_row="full", text=content)], len(lines)


def list_supported_files(docs_dir: Path) -> List[Path]:
    if not docs_dir.exists() or not docs_dir.is_dir():
        raise FileNotFoundError(f"Documents directory not found: {docs_dir}")
    files = [
        p
        for p in sorted(docs_dir.rglob("*"))
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return files


def inspect_documents(docs_dir: Path) -> DocumentInventory:
    """Inspect all supported documents in a folder and summarize their contents."""
    files = list_supported_files(docs_dir)
    doc_infos: List[DocumentInfo] = []
    has_csv = False
    has_pdf = False

    for path in files:
        ext = path.suffix.lower()
        columns: List[str] = []
        if ext == ".pdf":
            has_pdf = True
            sections, count = _read_pdf_sections(path)
        elif ext == ".csv":
            has_csv = True
            sections, count, columns = _read_csv_sections(path)
        else:
            sections, count = _read_text_sections(path)

        full_text = "\n".join(s.text for s in sections)
        preview = full_text[:600].strip()
        topics = _extract_top_keywords(full_text, limit=12)
        doc_infos.append(
            DocumentInfo(
                filename=path.name,
                file_type=ext.lstrip("."),
                size_bytes=path.stat().st_size,
                num_pages_or_rows=count,
                columns=columns,
                preview=preview,
                extracted_topics=topics,
            )
        )

    return DocumentInventory(
        docs_dir=str(docs_dir.resolve()),
        total_files=len(doc_infos),
        documents=doc_infos,
        has_csv=has_csv,
        has_pdf=has_pdf,
    )


def load_document_sections(docs_dir: Path) -> List[RawSection]:
    """Load all sections from all supported documents in docs_dir."""
    files = list_supported_files(docs_dir)
    all_sections: List[RawSection] = []
    for path in files:
        ext = path.suffix.lower()
        if ext == ".pdf":
            sections, _ = _read_pdf_sections(path)
        elif ext == ".csv":
            sections, _, _ = _read_csv_sections(path)
        else:
            sections, _ = _read_text_sections(path)
        all_sections.extend(sections)
    return all_sections


def chunk_sections(
    sections: List[RawSection],
    *,
    chunk_size: int = 700,
    chunk_overlap: int = 120,
) -> List[DocumentChunk]:
    """Split sections into overlapping character chunks while preserving source metadata."""
    chunk_size = max(150, chunk_size)
    chunk_overlap = max(0, min(chunk_overlap, chunk_size // 2))
    chunks: List[DocumentChunk] = []
    counter = 0

    for sec in sections:
        text = re.sub(r"\n{3,}", "\n\n", sec.text.strip())
        if not text:
            continue
        if len(text) <= chunk_size:
            counter += 1
            chunks.append(
                DocumentChunk(
                    chunk_id=f"chunk_{counter:04d}",
                    source_document=sec.source_document,
                    page_or_row=sec.page_or_row,
                    text=text,
                )
            )
            continue

        start = 0
        while start < len(text):
            end = min(len(text), start + chunk_size)
            if end < len(text):
                # Prefer breaking at newline or sentence boundary near the end
                split_pt = max(
                    text.rfind("\n", start + chunk_size // 2, end),
                    text.rfind(". ", start + chunk_size // 2, end),
                )
                if split_pt != -1 and split_pt > start + 100:
                    end = split_pt + 1
            piece = text[start:end].strip()
            if piece:
                counter += 1
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"chunk_{counter:04d}",
                        source_document=sec.source_document,
                        page_or_row=sec.page_or_row,
                        text=piece,
                    )
                )
            if end >= len(text):
                break
            next_start = end - chunk_overlap
            if next_start <= start:
                next_start = end
            start = next_start

    return chunks
