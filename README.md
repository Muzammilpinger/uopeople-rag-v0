# UoPeople Policy RAG v0

A from-scratch retrieval-augmented generation (RAG) CLI for answering questions about University of the People undergraduate policies. Developed for IEC Agentic AI Assignment 5.

## Run locally

Python 3.11, uv and a Gemini API key are required.

```bash
uv sync
cp .env.example .env
```

Add the Gemini key to the ignored .env file only. Never put a real key in .env.example.

If Hugging Face's cache points to an unavailable external drive, set:

```bash
export HF_HOME="$HOME/.cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
```

Query the corpus (on a fresh clone the retrieval module automatically builds the index):

```bash
uv run ask.py "Does transfer credit affect my GPA?"
```

On the first run, the local embedding model is downloaded. The index is stored locally and should be rebuilt with `uv run index.py` when documents change.

## Pipeline

- load.py: reads text, Markdown and text-based PDF documents and records their source.
- chunk.py: splits documents into 800-character chunks with a 150-character overlap, preserving context at boundaries without making prompts too large.
- index.py: creates normalized 384-dimensional all-MiniLM-L6-v2 embeddings and stores vectors plus chunk metadata.
- retrieve.py: embeds the question using the same model, uses the dot product of normalized vectors for cosine similarity, and returns the top five matches.
- prompt.py: builds context containing chunk IDs and source text, and instructs the model to answer only from that context.
- ask.py: calls Gemini Flash Lite, validates structured JSON using Pydantic, rejects low-similarity queries and rejects missing or invalid citation IDs.

No RAG framework or external vector database is used.

## Corpus and evaluation

11 original policy-summary Markdown documents derived from the publicly accessible 2026–27 UoPeople undergraduate catalog and transfer credit information. Each document contains its source URL; no private documents are included. The index contains 19 chunks (19 x 384 vectors).

Five example queries were tested successfully, with four grounded answers and one correct refusal. See examples.md for actual outputs and supporting chunk IDs. The generation model was switched from Gemini Flash to Flash Lite after intermittent HTTP 503 overload errors. API availability can affect response times and successful generation.

Citation-ID validation verifies that cited IDs belong to the retrieved context, but does not prove semantic entailment. The five examples were manually checked against the stored chunks. The 0.3 similarity threshold is a starting heuristic, not a calibrated guarantee.

This is an independent learning project, not an official university service. Consult the current official catalog for authoritative information.
