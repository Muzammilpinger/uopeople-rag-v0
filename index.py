import json
import numpy as np

from pathlib import Path
from sentence_transformers import SentenceTransformer
from load import load
from chunk import chunk

model = SentenceTransformer("all-MiniLM-L6-v2")

records = []

for doc in load("docs"):
    for i, piece in enumerate(chunk(doc["text"])):
        records.append({
            "id": f"{doc['source']}#{i}",
            "source": doc["source"],
            "text": piece
        })

vectors = model.encode(
    [r["text"] for r in records],
    normalize_embeddings=True
)

Path("index").mkdir(exist_ok=True)

np.save("index/vectors.npy", vectors)

with open("index/chunks.json", "w") as f:
    json.dump(records, f, indent=2)

print(f"Indexed {len(records)} chunks")
print(f"Vector shape: {vectors.shape}")