import json
import subprocess
import sys
from pathlib import Path
import numpy as np

from sentence_transformers import SentenceTransformer

# Build the index automatically on a fresh clone.
if not all(Path(p).exists() for p in ("index/vectors.npy", "index/chunks.json")):
    subprocess.run([sys.executable, "index.py"], check=True, stdout=sys.stderr)

model = SentenceTransformer("all-MiniLM-L6-v2")

vectors = np.load("index/vectors.npy")

with open("index/chunks.json") as f:
    records = json.load(f)


def retrieve(question, k=5):
    q = model.encode(
        question,
        normalize_embeddings=True
    )

    scores = vectors @ q
    top = np.argsort(-scores)[:k]

    return [
        records[i] | {"score": float(scores[i])}
        for i in top
    ]


if __name__ == "__main__":
    hits = retrieve("Does transfer credit affect my GPA?")

    for hit in hits:
        print(hit["id"], round(hit["score"], 3))
