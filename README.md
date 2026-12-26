# UoPeople Policy RAG | Project 2

An independent, from-scratch question-answering system for students navigating University of the People academic policies and transfer-credit equivalencies. Ask a question in plain English; receive structured JSON with exact chunk IDs, or an explicit refusal if the evidence is missing. This is an educational prototype, not official university advice.

**Live Gemini 3.5 Flash-Lite** · **20 golden questions** · **100% recall@5** on the 17 answerable questions.

**Demo:** [Watch the live Gemini project walkthrough on Loom](https://www.loom.com/share/2ce41ebeec4d4e6fb87be6c205b89912) · [Demo commands](DEMO.md). [Assignment 6 evaluation report](ASSIGNMENT_6.md).

## Results

Four runs use the same frozen golden set and 800-character/150-overlap chunking; only retrieval mode and PDF inclusion vary.

| Run | Chunks | Recall@5 | Hit@5 | All relevant@5 | Recall@1 | MRR@5 |
|---|---:|---:|---:|---:|---:|---:|
| v0 dense, original corpus | 19 | 100% | 100% | 100% | 70.6% | 91.2% |
| v1 hybrid, original corpus | 19 | 100% | 100% | 100% | 76.5% | 94.1% |
| Final dense + PDF | 20 | 100% | 100% | 100% | 70.6% | 91.2% |
| **Final hybrid + PDF** | **20** | **100%** | **100%** | **100%** | **76.5%** | **94.1%** |

Hybrid retrieval ties the saturated recall@5 baseline but improves top-one recall by 5.9 percentage points and MRR by 2.9 points. That is why it is retained. No invented improvement at k=5. The corpus is small, and these development questions are not a held-out benchmark; do not generalize the scores to other document sets.

- Recall@k is the mean fraction of each question's expected chunk IDs retrieved. Hit@k means at least one; strict/all-relevant requires every expected ID. MRR averages the reciprocal rank of the first relevant chunk.
- The 20-question [golden set](golden.json) includes direct, paraphrased, exact-term, multi-part, and 3 unanswerable prompts. Those three are excluded from retrieval recall and tested separately: 3/3 refused in offline mode and 3/3 in the live Gemini pipeline (one provider-generated refusal and two evidence-gate refusals).
- [Experiment CSV](experiments.csv), [per-question rankings](retrieval_details.json), [PDF and refusal results](smoke_results.json) are actual run artifacts. [Live results](live_results.json) contain 10/10 grounded policy answers, 2/2 PDF answers, and 3/3 correct refusals. All twelve answerable live samples returned an annotated citation; cited evidence was manually reviewed. The PDF generation initially refused both queries: a bracket-wrapped citation was rejected and the ACE-code row needed explicit column context. Exact bracket-normalization and PDF table context corrected both. [Initial run](pdf_initial_results.json) and [citation-fix run](pdf_citation_fix_results.json) retain those failures.

## Architecture

```mermaid
flowchart TD
    A[Markdown and PDF] --> B[Load and clean text per page]
    B --> C[800-character chunks / 150 overlap]
    C --> D[MiniLM embeddings + cached NumPy vectors]
    C --> E[BM25 lexical statistics]
    Q[Question] --> F[Cosine similarity]
    D --> F
    Q --> G[BM25 scores]
    E --> G
    F --> H[Reciprocal rank fusion]
    G --> H
    H --> I[Top 5 chunks]
    I --> J{Evidence gate}
    J -->|Insufficient| K[Refusal]
    J -->|Sufficient| L[Gemini or local extractive mode]
    L --> M[Structured answer + chunk IDs]
```

No LangChain, vector database or RAG framework. The loader, chunker, cosine retrieval, BM25, reciprocal rank fusion and MiniLM forward pass are implemented directly. Embeddings use the same pretrained all-MiniLM-L6-v2 weights as v0, pinned to revision 1110a243; NumPy inference was checked against the 19 stored v0 vectors (cosine agreement above 0.999998 for all). The model is local after download.

### Design decisions

- 800 characters with 150 overlap keeps the previous baseline comparable and mitigates boundary loss. Fixed windows can split sentences and tables.
- Dense search handles paraphrases; BM25 emphasizes rare terms such as course codes. RRF combines ranks without mixing incomparable raw scores (rank constant 60).
- k=5 balances recall and prompt size; k=1 misses useful evidence, especially for multi-part questions.
- A cosine threshold of 0.30 rejects clearly irrelevant requests. Gemini is instructed to use only cited evidence; output is validated against retrieved chunk IDs. Citations do not prove semantic entailment.
- The optional offline mode extracts evidence using local similarity and lexical checks. It is useful for a key-free demo, but it may refuse valid paraphrases or return only part of a multi-part answer. It is not a replacement for generative synthesis.
- SHA-256 fingerprinting rebuilds indexes when the document set changes.

## Messy document handling

The bundled [PDF excerpt](docs/12_sophia_transfer_excerpt.pdf) is page 5 of a December 1, 2026 browser-printed snapshot of [Sophia's public UoPeople partner transfer page](https://partneruopeople.sophia.org/). Only this public page was retained; decorative images and PDF annotations were removed. The text layer contains wrapped links, column breaks, navigation and rating artifacts. The loader normalizes Unicode, removes private-use glyphs, strips navigation boilerplate and isolated numeric rating counts, preserving the page citation. OCR-only pages are detected and skipped with a warning; OCR is not implemented.

Two tested PDF queries retrieve the exact page chunk at rank 1:
- Relational Databases → CS 2203 Databases 1, SOPH-0047, 3 credits.
- Web Development ACE ID → SOPH-0043.

The source is a historical snapshot, not a current transfer guarantee. Refer to the public partner page or university for current decisions.

## Cost per answer

The [ten-question live cost report](cost_live.csv) uses **actual Gemini 3.5 Flash-Lite provider usage**: mean 883.6 input tokens and 69.5 output tokens (including thinking where applicable). Using the standard paid text price of $0.30 per million input and $2.50 per million output tokens ([Google pricing](https://ai.google.dev/gemini-api/docs/pricing#gemini-35-flash-lite)), the mean estimated paid cost is **$0.00043883 per answer**, or $0.439 per 1,000 answers. Actual billing depends on the API tier. The ten successful calls used 8,836 input and 695 output tokens, equivalent to $0.0043883 at those rates. The earlier [local tokenizer estimate](cost_estimate.csv) is retained as a clearly labelled comparison, not actual Gemini usage. Transient provider 503/connectivity failures required bounded retries during the benchmark.


## Setup and reproduction

Python 3.11–3.13 and internet access for initial dependency/model download. No API key is required for the local mode.

```bash
git clone https://github.com/Muzammilpinger/uopeople-rag-v0.git
cd uopeople-rag-v0
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python index.py
python eval_recall.py
python verify.py
python cost.py
python ask.py --offline "What is the minimum ordinary undergraduate passing grade?"
python ask.py --offline "Which UoPeople course does Sophia Introduction to Relational Databases transfer to?"
python ask.py --offline "What is tomorrow's rainfall in Karachi?"
```

For Gemini generation (the primary project mode), copy `.env.example` to `.env` and add your own key. Then:

```bash
python ask.py "Does transfer credit affect my GPA?"
python live_eval.py
# Or run just the live cost measurement:
python cost.py --live
```

If the internet is restricted but the weights already exist, set `MINILM_PATH` to the directory containing `model.safetensors` and `tokenizer.json`. The cache is not committed. The CLI is usable independently of the evaluation.

Source documents are public policy paraphrases and a public transfer-equivalency snapshot, not private student records. API keys belong only in the ignored `.env`.
