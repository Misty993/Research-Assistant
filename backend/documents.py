"""科研资料解析与分块。"""

from __future__ import annotations

import csv
import io
from pathlib import Path

from docx import Document
from pypdf import PdfReader


ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".py", ".csv"}


def extract(path: Path) -> list[tuple[str, str]]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return [(f"第 {index + 1} 页", page.extract_text() or "") for index, page in enumerate(PdfReader(path).pages)]
    if suffix == ".docx":
        doc = Document(path)
        text = "\n".join(paragraph.text for paragraph in doc.paragraphs if paragraph.text.strip())
        return [("正文", text)]
    if suffix == ".csv":
        text = path.read_text(encoding="utf-8-sig", errors="replace")
        parsed = list(csv.reader(io.StringIO(text)))
        return [(f"第 {index + 1}-{min(index + 40, len(parsed))} 行", "\n".join(", ".join(row) for row in parsed[index:index + 40])) for index in range(0, len(parsed), 40)]
    return [("正文", path.read_text(encoding="utf-8", errors="replace"))]


def chunk_sections(sections: list[tuple[str, str]], size: int = 1200, overlap: int = 150) -> list[tuple[str, str]]:
    chunks: list[tuple[str, str]] = []
    for locator, text in sections:
        cleaned = "\n".join(line.strip() for line in text.splitlines() if line.strip())
        if not cleaned:
            continue
        start = 0
        part = 1
        while start < len(cleaned):
            content = cleaned[start:start + size]
            chunks.append((f"{locator} · 片段 {part}", content))
            if start + size >= len(cleaned):
                break
            start += size - overlap
            part += 1
    return chunks
