"""Section-aware + parent-child chunking of 10-K/10-Q text.

10-K/10-Q text begins with a table of contents ("Item 1.  Business .... 1") and then the
real body sections ("Item 1. Business"). We split on body Item headers (rejecting TOC lines,
which end in a page number), so chunks never straddle Item boundaries — important because a
question about Risk Factors (Item 1A) should not retrieve MD&A (Item 7) noise.

Parent-child: small child chunks are what we embed/retrieve; the larger parent section is
available to feed the generator fuller context. Every chunk carries its filing accession so
retrieval can be scored against the XBRL gold filing.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass

from rich.console import Console

from filinglens.config import DATA_DIR, FILINGS_DIR

console = Console()
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"
MANIFEST_PATH = FILINGS_DIR / "manifest.jsonl"

# Body Item header at line start: "Item 7. Management's Discussion ..." or "Item 7: ...".
# Some filers (e.g. AMAT) use a colon instead of a period after the item number.
_HEADER_RE = re.compile(r"^[ \t]*Item[ \t]+(\d{1,2}[A-C]?)[.:][ \t]+(\S.*?)[ \t]*$", re.IGNORECASE | re.MULTILINE)
# TOC lines end with whitespace + a page number; reject those.
_TOC_TAIL_RE = re.compile(r"\s{2,}\d+\s*$")
_PART_RE = re.compile(r"^[ \t]*PART[ \t]+([IVX]+)", re.IGNORECASE | re.MULTILINE)


@dataclass
class Chunk:
    id: str
    accession: str
    ticker: str
    form: str
    section: str
    parent_id: str
    text: str
    char_start: int


def split_sections(text: str) -> list[tuple[str, str, int]]:
    """Return [(item_label, title, start_offset)] for real body sections, in order."""
    # map line-start offsets of PART markers so we can qualify duplicate item numbers (10-Q)
    parts = [(m.start(), m.group(1).upper()) for m in _PART_RE.finditer(text)]

    def part_for(offset: int) -> str:
        cur = ""
        for pos, label in parts:
            if pos <= offset:
                cur = label
            else:
                break
        return cur

    headers: list[tuple[str, str, int]] = []
    for m in _HEADER_RE.finditer(text):
        line = text[m.start() : text.find("\n", m.start()) if text.find("\n", m.start()) != -1 else len(text)]
        if _TOC_TAIL_RE.search(line):
            continue  # table-of-contents entry, not a body header
        item = f"Item {m.group(1).upper()}"
        part = part_for(m.start())
        label = f"Part {part} {item}" if part else item
        title = m.group(2).strip()
        headers.append((label, title, m.start()))

    # de-dup consecutive identical labels (defensive); keep first body occurrence
    sections: list[tuple[str, str, int]] = []
    seen_at: dict[str, int] = {}
    for label, title, start in headers:
        if label in seen_at:
            continue
        seen_at[label] = start
        sections.append((label, title, start))
    return sections


def _windows(text: str, size: int, overlap: int) -> list[tuple[int, str]]:
    """Sliding char windows; returns (char_start, text)."""
    if len(text) <= size:
        return [(0, text)] if text.strip() else []
    step = max(1, size - overlap)
    out: list[tuple[int, str]] = []
    for start in range(0, len(text), step):
        piece = text[start : start + size]
        if piece.strip():
            out.append((start, piece))
        if start + size >= len(text):
            break
    return out


def chunk_filing(
    text: str,
    *,
    accession: str,
    ticker: str,
    form: str,
    child_size: int = 1200,
    overlap: int = 150,
    parent_size: int = 6000,
) -> list[Chunk]:
    """Chunk one filing into child chunks (parent_id links to the parent section window)."""
    sections = split_sections(text)
    if not sections:
        # fall back to a single pseudo-section over the whole document
        sections = [("Document", form, 0)]

    # section bodies = text between consecutive headers
    bounds = [s[2] for s in sections] + [len(text)]
    chunks: list[Chunk] = []
    for i, (label, _title, start) in enumerate(sections):
        body = text[start : bounds[i + 1]]
        safe_label = label.replace(" ", "_")
        for p_idx, (p_off, parent_text) in enumerate(_windows(body, parent_size, 0)):
            parent_id = f"{accession}::{safe_label}::p{p_idx}"
            for c_idx, (c_off, child_text) in enumerate(_windows(parent_text, child_size, overlap)):
                chunks.append(
                    Chunk(
                        id=f"{parent_id}::c{c_idx}",
                        accession=accession,
                        ticker=ticker,
                        form=form,
                        section=label,
                        parent_id=parent_id,
                        text=child_text,
                        char_start=start + p_off + c_off,
                    )
                )
    return chunks


def iter_manifest() -> list[dict]:
    if not MANIFEST_PATH.exists():
        return []
    return [json.loads(line) for line in MANIFEST_PATH.read_text().splitlines() if line.strip()]


def chunk_all(limit: int | None = None) -> int:
    """Chunk every filing in the manifest -> data/chunks.jsonl. Returns chunk count."""
    records = iter_manifest()
    if limit:
        records = records[:limit]
    total = 0
    with CHUNKS_PATH.open("w") as out:
        for rec in records:
            fpath = FILINGS_DIR.parent / rec["path"]
            try:
                text = fpath.read_text()
            except OSError:
                continue
            for ch in chunk_filing(
                text, accession=rec["accession"], ticker=rec["ticker"], form=rec["form"]
            ):
                out.write(json.dumps(asdict(ch)) + "\n")
                total += 1
    console.print(f"[green]Wrote {total} chunks from {len(records)} filings -> {CHUNKS_PATH}[/green]")
    return total
