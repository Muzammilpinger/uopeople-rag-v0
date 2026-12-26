"""Ten fixed answerable prompts: token estimate or actual API usage."""
import argparse
import csv
import json
from pathlib import Path
from tokenizers import Tokenizer
from embeddings import model
from ask import ask
from prompt import build
from retrieve import retrieve

ROOT = Path(__file__).resolve().parent
INPUT_PRICE, OUTPUT_PRICE = 0.30, 2.50  # Gemini 3.5 Flash-Lite standard paid tier


def run(live=False):
    data = [x for x in json.loads((ROOT / "golden.json").read_text()) if x["chunk_ids"]][:10]
    tokenizer = Tokenizer.from_str(model()[0].to_str())
    tokenizer.no_truncation()
    tokenizer.no_padding()
    rows = []
    for g in data:
        q = g["question"]
        if live:
            _, usage = ask(q, return_usage=True)
            inp, out = (usage["input_tokens"], usage["output_tokens"]) if usage else (0, 0)
        else:
            inp = len(tokenizer.encode(build(q, retrieve(q)), add_special_tokens=False).ids)
            out = len(tokenizer.encode(json.dumps({"answer":g["answer"],"sources":g["chunk_ids"],"found":True}),
                                       add_special_tokens=False).ids)
        rows.append({"question": q, "mode": "provider" if live else "estimate",
                     "input_tokens": inp, "output_tokens": out,
                     "usd": (inp*INPUT_PRICE+out*OUTPUT_PRICE)/1_000_000})
    with (ROOT / ("cost_live.csv" if live else "cost_estimate.csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)
    print("Mean input:", sum(r["input_tokens"] for r in rows)/len(rows),
          "Mean output:", sum(r["output_tokens"] for r in rows)/len(rows),
          "USD/answer:", sum(r["usd"] for r in rows)/len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    run(parser.parse_args().live)
