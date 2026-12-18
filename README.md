# UoPeople Policy RAG v0

IEC Agentic AI Assignment 5 — starter project, in development.

An independent educational prototype for question answering over public University of the People policy information. This is not an official university service. The documents are original paraphrased study notes based on the linked public sources, checked against the 2026–27 undergraduate catalog on 18 December 2026. Check the current catalog for authoritative policy.

## Setup

Install Python 3.11 and uv, then run:

```sh
uv sync
cp .env.example .env
```

Configure GEMINI_API_KEY locally in .env. Never commit your API key.

## Target pipeline

Load documents, split text with overlap (initial target 800 characters with 150-character overlap), encode with a local embedding model, save NumPy vectors and chunk records, rank by cosine similarity, retrieve the top five, generate a grounded answer with source/chunk citations, or refuse when unsupported.

## Target CLI (not yet implemented)

```sh
uv run index.py
uv run ask.py "What is the minimum passing grade?"
```

## Status

Starter scaffold and source corpus are ready. Implement and test the pipeline during the lesson. Replace placeholders in examples.md with actual outputs before submission.
