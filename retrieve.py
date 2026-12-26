"""Dense baseline and independently implemented BM25 + rank fusion."""
import math
import re
from collections import Counter
from functools import lru_cache
import numpy as np
from embeddings import encode
from index import build


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class Retriever:
    def __init__(self, include_pdf=True):
        self.chunks, self.vectors = build(include_pdf)
        self.terms = [Counter(tokens(c["text"])) for c in self.chunks]
        self.lengths = np.array([sum(t.values()) for t in self.terms])
        self.df = Counter(word for row in self.terms for word in row)
        self.avg = max(1, self.lengths.mean())

    def bm25(self, question):
        n = len(self.chunks)
        result = np.zeros(n)
        for word in set(tokens(question)):
            df = self.df[word]
            if not df:
                continue
            idf = math.log(1 + (n - df + .5) / (df + .5))
            freq = np.array([row[word] for row in self.terms])
            result += idf * freq * 2.2 / (freq + 1.2 * (.25 + .75 * self.lengths / self.avg))
        return result

    def retrieve(self, question, k=5, method="hybrid"):
        if k < 1:
            raise ValueError("k must be positive")
        dense = self.vectors @ encode([question])[0]
        lexical = self.bm25(question)
        order = np.argsort(-dense, kind="stable")
        if method == "hybrid":
            fused = np.zeros(len(dense))
            for rank, i in enumerate(order, 1):
                fused[i] += 1 / (60 + rank)
            for rank, i in enumerate(np.argsort(-lexical, kind="stable"), 1):
                if lexical[i] > 0:
                    fused[i] += 1 / (60 + rank)
            order = np.argsort(-fused, kind="stable")
        elif method != "dense":
            raise ValueError("Unknown retrieval method")
        return [self.chunks[i] | {"score": float(dense[i]), "keyword_score": float(lexical[i])}
                for i in order[:k]]


@lru_cache(maxsize=2)
def get_retriever(include_pdf=True):
    return Retriever(include_pdf)


def retrieve(question, k=5, method="hybrid"):
    return get_retriever().retrieve(question, k, method)
