"""MiniLM inference without a RAG framework or a PyTorch runtime.

Uses the original published weights and tokenizer. Operations are BERT's
embedding, six transformer blocks, mean pooling and L2 normalization.
"""
import math
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
from tokenizers import Tokenizer

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


@lru_cache(maxsize=1)
def model():
    # Read a pre-existing model cache before trying the network.
    local = Path.home() / ".cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots" / REVISION
    path = Path(os.environ.get("MINILM_PATH", str(local)))
    if not (path / "model.safetensors").is_file():
        from huggingface_hub import snapshot_download
        path = Path(snapshot_download(MODEL, revision=REVISION,
                                     allow_patterns=["model.safetensors", "tokenizer.json"]))
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    tok.enable_truncation(max_length=256)
    tok.no_padding()
    return tok, load_file(str(path / "model.safetensors"))


def encode(texts):
    tok, w = model()
    def dense(x, p):
        return x @ w[p + ".weight"].T + w[p + ".bias"]
    def norm(x, p):
        centered = x - x.mean(axis=-1, keepdims=True)
        return centered / np.sqrt((centered ** 2).mean(axis=-1, keepdims=True) + 1e-12) * w[p + ".weight"] + w[p + ".bias"]
    output = []
    for t in texts:
        ids = tok.encode(t).ids
        n = len(ids)
        x = norm(w["embeddings.word_embeddings.weight"][ids] +
                 w["embeddings.position_embeddings.weight"][:n] +
                 w["embeddings.token_type_embeddings.weight"][0], "embeddings.LayerNorm")
        for i in range(6):
            p = f"encoder.layer.{i}"
            a = p + ".attention.self"
            q, k, v = [dense(x, a + "." + key).reshape(n, 12, 32).transpose(1, 0, 2)
                       for key in ("query", "key", "value")]
            score = (q @ k.transpose(0, 2, 1)) / math.sqrt(32)
            prob = np.exp(score - score.max(axis=-1, keepdims=True))
            prob /= prob.sum(axis=-1, keepdims=True)
            context = (prob @ v).transpose(1, 0, 2).reshape(n, 384)
            x = norm(x + dense(context, p + ".attention.output.dense"), p + ".attention.output.LayerNorm")
            z = dense(x, p + ".intermediate.dense")
            # Standard tanh approximation of GELU; validated against v0 stored vectors.
            z = 0.5 * z * (1 + np.tanh(np.sqrt(2 / np.pi) * (z + 0.044715 * z ** 3)))
            x = norm(x + dense(z, p + ".output.dense"), p + ".output.LayerNorm")
        pooled = x.mean(axis=0)
        output.append(pooled / np.linalg.norm(pooled))
    return np.asarray(output, dtype=np.float32)
