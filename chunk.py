
from load import load


def chunk(text, size=800, overlap=150):
    assert 0 <= overlap < size

    chunks = []
    start = 0

    while start < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap

    return [c.strip() for c in chunks if c.strip()]


if __name__ == "__main__":
    docs = load("docs")

    for doc in docs:
        pieces = chunk(doc["text"])
        print(doc["source"], len(pieces), "chunks")