"""Stable, overlapping character chunks. Original v0 window retained."""


def chunk(text, size=800, overlap=150):
    if not 0 <= overlap < size:
        raise ValueError("require 0 <= overlap < size")
    return [text[i:i + size].strip() for i in range(0, len(text), size - overlap)
            if text[i:i + size].strip()]


def records(documents):
    return [{"id": f"{doc['source']}#{i}", "source": doc["source"], "text": part}
            for doc in documents for i, part in enumerate(chunk(doc["text"]))]
