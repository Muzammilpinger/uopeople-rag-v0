"""Run actual Gemini generation, record provider token usage and citation checks.

Set GEMINI_API_KEY in .env before running. No key, prompt credentials, or
private documents are written to the report.
"""
import csv
import json
import os
import time
from pathlib import Path

from ask import MODEL, ask
from retrieve import retrieve

ROOT = Path(__file__).resolve().parent
INPUT_PRICE, OUTPUT_PRICE = 0.30, 2.50


def generate(question):
    for attempt in range(3):
        try:
            start = time.monotonic()
            result, usage = ask(question, return_usage=True)
            return result, usage, round(time.monotonic()-start, 3)
        except Exception as exc:
            status = getattr(exc, "code", None)
            if status not in (429, 500, 502, 503, 504) and type(exc).__name__ not in ("ConnectError","ReadTimeout","TimeoutError"):
                raise
            if attempt == 2:
                raise
            print(f"Transient {type(exc).__name__} ({status}); retrying", flush=True)
            time.sleep(3 * (attempt+1))


def run(pdf_only=False):
    golden = json.loads((ROOT / "golden.json").read_text())
    benchmark = [g | {"group":"cost"} for g in golden if g["chunk_ids"]][:10]
    pdf = [{"question":"Which UoPeople course does Sophia Introduction to Relational Databases transfer to?",
            "answer":"CS 2203 Databases 1, 3 credits, SOPH-0047","chunk_ids":["12_sophia_transfer_excerpt.pdf p1#0"],"group":"pdf"},
           {"question":"What is the ACE ID of Introduction to Web Development?",
            "answer":"SOPH-0043","chunk_ids":["12_sophia_transfer_excerpt.pdf p1#0"],"group":"pdf"}]
    refusal = [g | {"group":"refusal"} for g in golden if g["type"] == "must_refuse"]
    rows=[r for r in json.loads((ROOT/"live_results.json").read_text()) if r["group"]!="pdf"] if pdf_only else []
    for item in (pdf if pdf_only else benchmark + pdf + refusal):
        q=item["question"]
        expected=set(item["chunk_ids"])
        try:
            result, usage, elapsed=generate(q)
            hits=retrieve(q)
            usage=usage or {"input_tokens":0,"output_tokens":0}
            cited=set(result.sources)
            row={"group":item["group"],"question":q,"expected_answer":item["answer"],
                 "expected_chunks":sorted(expected),"result":result.model_dump(),
                 "api_called":bool(usage["input_tokens"]),
                 "citation_check":bool(expected & cited) if expected else not result.found and not cited,
                 "cited_evidence":[{"id":h["id"],"text":h["text"]} for h in hits if h["id"] in cited],
                 "input_tokens":usage["input_tokens"],"output_tokens":usage["output_tokens"],
                 "estimated_usd":(usage["input_tokens"]*INPUT_PRICE+usage["output_tokens"]*OUTPUT_PRICE)/1_000_000,
                 "seconds":elapsed}
        except Exception as exc:
            row={"group":item["group"],"question":q,"error":type(exc).__name__,"status":getattr(exc,"code",None)}
        rows.append(row)
        (ROOT/"live_results.json").write_text(json.dumps(rows,indent=2,ensure_ascii=False)+"\n")
        print(q, row.get("result",row.get("error")), flush=True)
    costs=[r for r in rows if r["group"]=="cost" and r.get("api_called")]
    cols=["question","input_tokens","output_tokens","estimated_usd","seconds"]
    with (ROOT/"cost_live.csv").open("w",newline="") as fp:
        writer=csv.DictWriter(fp,fieldnames=cols,extrasaction="ignore",lineterminator="\n")
        writer.writeheader(); writer.writerows(costs)
    if costs:
        print("Live samples:",len(costs),"Mean input:",sum(r["input_tokens"] for r in costs)/len(costs),
              "Mean output:",sum(r["output_tokens"] for r in costs)/len(costs),
              "Mean USD:",sum(r["estimated_usd"] for r in costs)/len(costs),flush=True)
    assert len(costs)==10,"Incomplete cost sample"


if __name__ == "__main__":
    run()
