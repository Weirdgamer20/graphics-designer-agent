"""Extract structured text and TOC metadata from The Fundamentals of Graphic Design PDF."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pymupdf

PDF_PATH = Path(__file__).resolve().parent.parent / "epdf-pub_the-fundamentals-of-graphic-design.pdf"
OUTPUT_PATH = Path(__file__).resolve().parent.parent / "data" / "book_pages.json"


def build_page_section_map(toc: list[list[Any]], num_pages: int) -> dict[int, dict[str, str]]:
    """Map each 1-based page number to its active chapter and section from the TOC."""
    # Sort TOC entries by 1-based page number
    sorted_toc = sorted(toc, key=lambda item: item[2])
    page_map: dict[int, dict[str, str]] = {}

    current_chapter = "Front Matter"
    current_section = "Front Matter"
    toc_idx = 0

    for page_num in range(1, num_pages + 1):
        while toc_idx < len(sorted_toc) and sorted_toc[toc_idx][2] <= page_num:
            level, title, _ = sorted_toc[toc_idx]
            clean_title = " ".join(title.split())
            if level == 1:
                current_chapter = clean_title
                current_section = clean_title
            else:
                current_section = clean_title
            toc_idx += 1

        page_map[page_num] = {
            "chapter": current_chapter,
            "section": current_section,
        }

    return page_map


def clean_page_text(text: str) -> str:
    """Normalize whitespace and hyphenation artifacts in extracted PDF text."""
    # Join words split across line breaks with hyphens
    text = re.sub(r"-\s*\n\s*", "", text)
    # Collapse excessive blank lines while keeping paragraph breaks
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Normalize spaces/tabs on each line
    lines = [" ".join(line.split()) for line in text.splitlines()]
    cleaned = "\n".join(lines).strip()
    return cleaned


def extract_pdf(pdf_path: Path = PDF_PATH, output_path: Path = OUTPUT_PATH) -> list[dict[str, Any]]:
    """Extract all pages from the PDF with chapter/section metadata and save as JSON."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    doc = pymupdf.open(str(pdf_path))
    toc = doc.get_toc()
    page_sections = build_page_section_map(toc, len(doc))

    pages: list[dict[str, Any]] = []
    for idx in range(len(doc)):
        page_num = idx + 1
        raw_text = doc[idx].get_text("text")
        cleaned_text = clean_page_text(raw_text)
        meta = page_sections.get(page_num, {"chapter": "Unknown", "section": "Unknown"})

        pages.append(
            {
                "page": page_num,
                "chapter": meta["chapter"],
                "section": meta["section"],
                "text": cleaned_text,
                "char_count": len(cleaned_text),
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(pages, indent=2, ensure_ascii=False), encoding="utf-8")
    return pages


if __name__ == "__main__":
    extracted = extract_pdf()
    non_empty = sum(1 for p in extracted if p["char_count"] > 50)
    total_chars = sum(p["char_count"] for p in extracted)
    print(f"Extracted {len(extracted)} pages ({non_empty} non-empty, {total_chars:,} chars) -> {OUTPUT_PATH}")
