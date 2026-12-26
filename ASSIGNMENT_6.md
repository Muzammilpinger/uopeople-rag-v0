# Assignment 6 — Retrieval Evaluation Report

**Corpus:** Eleven public UoPeople policy summaries. **Golden set:** 20 questions covering five categories. Seventeen contain one or more expected chunk IDs; three are intentionally unanswerable.

## Method

Both runs use the same original corpus, 800-character windows, 150-character overlap, and normalized all-MiniLM-L6-v2 embeddings. The one retrieval change is introducing BM25 keyword ranking alongside cosine similarity, with reciprocal rank fusion (constant 60). All metrics are computed from the frozen [golden set](golden.json).

| Run | Recall@5 | Hit@5 | Strict@5 | Recall@1 | MRR@5 |
|---|---:|---:|---:|---:|---:|
| v0 dense only | 100% | 100% | 100% | 70.59% | 91.18% |
| v1 hybrid | 100% | 100% | 100% | 76.47% | 94.12% |

Mean recall@5 = average of retrieved relevant chunks / expected chunks per answerable question. Hit@5 counts at least one relevant chunk; strict counts every relevant chunk. MRR@5 uses the reciprocal rank of the first relevant chunk. The three unanswerable questions have no expected IDs and are evaluated on the answer, not recall.

## Golden set coverage

- Direct: 3
- Exact term: 4
- Paraphrase: 6
- Multi-part: 4
- Must refuse: 3

All 17 answerable queries retrieved every annotated chunk in both top-five lists. The improvement is at the top of the rankings rather than at k=5: hybrid improves recall@1 by 5.88 points and MRR@5 by 2.94 points. The exact-term component helps BM25 find course identifiers and abbreviations. I retained hybrid retrieval because it prioritizes useful evidence earlier while keeping recall@5 unchanged. The corpus is small, and this is a development evaluation, not a held-out test. No claim of 100% general accuracy is made.

## Reproduce

After following the [README](README.md) setup:

```bash
python eval_recall.py
python verify.py
```

The script writes [experiments.csv](experiments.csv) and [retrieval_details.json](retrieval_details.json), including each expected ID and ordered top-five retrieval list. The final version also ingests a public Sophia transfer-equivalency PDF; the same golden set is rerun to test for regression.
