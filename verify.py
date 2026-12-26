"""Repeatable checks for PDF retrieval, answer citations and refusal."""
import json
from pathlib import Path
from ask import ask
from retrieve import retrieve

ROOT = Path(__file__).resolve().parent
pdf_id = "12_sophia_transfer_excerpt.pdf p1#0"
checks = [
    ("Which UoPeople course does Sophia Introduction to Relational Databases transfer to?", pdf_id, "CS 2203"),
    ("What is the ACE ID of Introduction to Web Development?", pdf_id, "SOPH-0043"),
    ("What is the minimum ordinary undergraduate passing grade?", "02_grading_scale.md#0", "D-minus"),
]
rows = []
for q, cid, phrase in checks:
    hits = retrieve(q)
    assert cid in [h["id"] for h in hits]
    assert phrase in next(h for h in hits if h["id"] == cid)["text"]
    a = ask(q, offline=True)
    assert a.found and phrase in a.answer and cid in a.sources, (q, a)
    rows.append(dict(question=q, expected_chunk=cid, expected_phrase=phrase,
                     rank=1+[h["id"] for h in hits].index(cid), offline=a.model_dump()))
    print(q, a.model_dump_json())
for g in json.loads((ROOT / "golden.json").read_text()):
    if g["type"] == "must_refuse":
        a = ask(g["question"], offline=True)
        assert not a.found and not a.sources, (g["question"], a)
        rows.append(dict(question=g["question"], offline=a.model_dump()))
(ROOT / "smoke_results.json").write_text(json.dumps(rows, indent=2)+"\n")
print("PDF retrieval and 3 refusal tests passed.")
