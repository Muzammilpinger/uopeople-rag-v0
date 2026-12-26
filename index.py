"""Build reproducible indexes for the original and extended corpora."""
import hashlib
import json
from pathlib import Path
import numpy as np
from chunk import records
from embeddings import encode, REVISION
from load import ROOT, load


def build(include_pdf=True):
    chunks = records(load(include_pdf=include_pdf))
    if not chunks:
        raise ValueError("No documents with text")
    serialized = json.dumps(chunks, ensure_ascii=False, sort_keys=True)
    fingerprint = hashlib.sha256((REVISION + serialized).encode()).hexdigest()
    folder = ROOT / "index"
    folder.mkdir(exist_ok=True)
    prefix = folder / ("final" if include_pdf else "original")
    meta, vec = prefix.with_suffix(".json"), prefix.with_suffix(".npy")
    if meta.exists() and vec.exists():
        cached = json.loads(meta.read_text())
        vectors = np.load(vec, allow_pickle=False)
        if cached.get("fingerprint") == fingerprint and vectors.shape == (len(chunks), 384):
            return chunks, vectors
    vectors = encode([c["text"] for c in chunks])
    np.save(vec, vectors)
    meta.write_text(json.dumps({"fingerprint": fingerprint, "chunks": chunks}, indent=2, ensure_ascii=False))
    return chunks, vectors


if __name__ == "__main__":
    chunks, vectors = build()
    print(f"Indexed {len(chunks)} chunks; shape {vectors.shape}")
