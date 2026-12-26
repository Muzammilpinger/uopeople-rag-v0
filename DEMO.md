# Two-minute live demo checklist

Record your own screen and narration. Never display or open your API key or .env file on screen.

From an activated virtual environment, with GEMINI_API_KEY configured:

**0:00–0:20 — Intro**
Show the README, explain the purpose and the pipeline: own chunker, local dense retrieval + BM25, Gemini answer with citations.

**0:20–0:40 — Evaluation**

```bash
python eval_recall.py
```

Explain: recall@5 100% for both methods; recall@1 improved from 70.59% to 76.47%. 20 questions, 17 answerable and three refusal tests.

**0:40–1:10 — Live policy question**

```bash
python ask.py "What is the minimum ordinary undergraduate passing grade?"
```

Expected: D-minus with source 02_grading_scale.md#0.

**1:10–1:35 — Live PDF question**

```bash
python ask.py "Which UoPeople course does Sophia Introduction to Relational Databases transfer to?"
```

Expected: CS 2203 Databases 1, citation 12_sophia_transfer_excerpt.pdf p1#0.

**1:35–1:50 — Refusal**

```bash
python ask.py "What is the password for the student portal administrator?"
```

Expected: I don't know, found false, no sources. The verified benchmark called Gemini for this question and it refused; if the provider is unavailable, retry before recording.

**1:50–2:00 — Results**
Show cost_live.csv and README. Mean input 883.6/output 69.5 actual provider tokens. Estimated standard paid rate $0.00043883 per answer.

Upload the finished recording to Google Drive (viewer link) or YouTube unlisted and replace the pending demo link at the top of README.md. Do not submit Classroom until reviewed.
