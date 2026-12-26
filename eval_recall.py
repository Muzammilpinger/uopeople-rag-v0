"""Frozen golden set; compare retrieval without calling a generator."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from retrieve import get_retriever

ROOT = Path(__file__).resolve().parent


def run(k=5):
    golden = json.loads((ROOT / "golden.json").read_text())
    assert len(golden) == 20
    runs = []
    detail = []
    for name, pdf, mode in [("v0 dense / original", False, "dense"),
                            ("v1 hybrid / original", False, "hybrid"),
                            ("final dense / PDF", True, "dense"),
                            ("final hybrid / PDF", True, "hybrid")]:
        retriever = get_retriever(pdf)
        valid = {c["id"] for c in retriever.chunks}
        per_type = defaultdict(list)
        for g in golden:
            want = set(g["chunk_ids"])
            assert want <= valid
            if not want:
                continue  # refusal is evaluated separately
            got = [c["id"] for c in retriever.retrieve(g["question"], k, mode)]
            overlap = want.intersection(got)
            metrics = (len(overlap) / len(want), bool(overlap), want <= set(got))
            per_type[g["type"]].append(metrics)
            detail.append(dict(run=name, question=g["question"], expected=sorted(want),
                               retrieved=got, recall=metrics[0], hit=metrics[1], strict=metrics[2],
                               reciprocal_rank=next((1/(i+1) for i,c in enumerate(got) if c in want),0),
                               recall1=len(want.intersection(got[:1]))/len(want)))
        all_metrics = [m for group in per_type.values() for m in group]
        result = dict(run=name, chunks=len(retriever.chunks), k=k, questions=len(all_metrics),
                      recall=sum(m[0] for m in all_metrics)/len(all_metrics),
                      hit_rate=sum(m[1] for m in all_metrics)/len(all_metrics),
                      strict=sum(m[2] for m in all_metrics)/len(all_metrics))
        rows = [r for r in detail if r["run"] == name]
        result["mrr_at_k"] = sum(r["reciprocal_rank"] for r in rows)/len(rows)
        result["recall_at_1"] = sum(r["recall1"] for r in rows)/len(rows)
        runs.append(result)
        print(name, result)
        for kind, metrics in per_type.items():
            print(" ", kind, f"{sum(m[0] for m in metrics)/len(metrics):.3f}")
        for row in detail:
            if row["run"] == name and not row["strict"]:
                print(" MISS", row["question"], "missing", set(row["expected"])-set(row["retrieved"]))
    if k == 5:
        with (ROOT / "experiments.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(runs[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(runs)
        (ROOT / "retrieval_details.json").write_text(json.dumps(detail, indent=2)+"\n")
    return runs


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--k", type=int, default=5)
    run(p.parse_args().k)
