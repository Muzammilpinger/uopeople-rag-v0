"""Ingest local text, Markdown and text-layer PDF pages."""
import re
import sys
import unicodedata
from pathlib import Path
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent


def clean_pdf(text):
    text = unicodedata.normalize("NFKC", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Co")
    text = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", text)
    text = re.sub(r"\(/[^)]*\)", "", text)  # printed navigation links
    lines = []
    for line in text.splitlines():
        line = re.sub(r"\s+", " ", line).strip()
        if line and not line.isdigit() and not line.startswith(("Become a Member", "How It Works Plans", "Sophia Course U of People")):
            lines.append(line)
    return "\n".join(lines)


def load(folder=ROOT / "docs", include_pdf=True):
    records = []
    for path in sorted(Path(folder).iterdir()):
        if path.suffix.lower() in (".txt", ".md"):
            records.append({"source": path.name, "text": path.read_text(encoding="utf-8")})
        elif include_pdf and path.suffix.lower() == ".pdf":
            for i, page in enumerate(PdfReader(path).pages, 1):
                text = clean_pdf(page.extract_text() or "")
                if not text:
                    print(f"Warning: {path.name} p{i} has no text layer; OCR required.", file=sys.stderr)
                    continue
                records.append({"source": f"{path.name} p{i}", "text": text})
    return records
