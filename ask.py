"""Cited JSON answers, with an optional Gemini generator and local evidence fallback."""
import argparse
import json
import os
import re
from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel
from embeddings import encode
from retrieve import retrieve, tokens
from prompt import build

MODEL = "gemini-3.5-flash-lite"
ROOT = Path(__file__).resolve().parent
STOP = set("a an the i my is are of to and or what which how can does do for from in on with it be when will if as at so by me".split())


class Answer(BaseModel):
    answer: str
    sources: list[str]
    found: bool


def refusal():
    return Answer(answer="I don't know.", sources=[], found=False)


def relevant(question, hits):
    # A pragmatic gate, not a proof of answerability.
    return bool(hits) and max(h["score"] for h in hits) >= .30


def offline_answer(question, hits):
    """Return verbatim evidence, not an invented answer. Conservative lexical gate."""
    if not relevant(question, hits):
        return refusal()
    terms = set(tokens(question)) - STOP
    candidates = []
    for hit in hits:
        if hit["score"] < .28:
            continue
        text = hit["text"].split("Source:")[0].strip()
        if ".pdf p" in hit["source"]:
            # Table rows are split over multiple lines, so retain the complete excerpt.
            parts, row = [], []
            for line in text.splitlines():
                row.append(line)
                if re.search(r"SOPH-\d{4}\s+\d+$", line):
                    parts.append(" ".join(row))
                    row = []
            if not parts:
                parts = [text]
        else:
            parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text)
                     if len(s.strip()) > 25 and not s.startswith("#")]
        for part in parts:
            common = len(terms & set(tokens(part)))
            if common >= 2:
                candidates.append((part, hit["id"], common))
    if not candidates:
        return refusal()
    import numpy as np
    q = encode([question])[0]
    scores = encode([c[0] for c in candidates]) @ q
    best = max(range(len(candidates)), key=lambda i: float(scores[i]) + .035*candidates[i][2])
    if scores[best] < .36:
        return refusal()
    part, cid, _ = candidates[best]
    return Answer(answer=part, sources=[cid], found=True)


def ask(question, offline=False, return_usage=False):
    hits = retrieve(question)
    usage = None
    if not relevant(question, hits):
        result = refusal()
    elif offline:
        result = offline_answer(question, hits)
    else:
        load_dotenv(ROOT / ".env")
        key = os.getenv("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("Set GEMINI_API_KEY in .env or pass --offline.")
        from google import genai
        from google.genai import types
        client = genai.Client(api_key=key)
        response = client.models.generate_content(
            model=os.getenv("GEMINI_MODEL", MODEL),
            contents=build(question, hits),
            config=types.GenerateContentConfig(response_mime_type="application/json", response_schema=Answer,
                                               temperature=0, max_output_tokens=512))
        result = Answer.model_validate_json(response.text)
        m = response.usage_metadata
        if m:
            usage = {"input_tokens": m.prompt_token_count or 0,
                     "output_tokens": (m.candidates_token_count or 0) + (m.thoughts_token_count or 0)}
        valid = {h["id"] for h in hits}
        # The prompt wraps IDs in brackets; normalize only an exact valid ID.
        result.sources = [src[1:-1] if src.startswith("[") and src.endswith("]")
                          and src[1:-1] in valid else src for src in result.sources]
        if not result.found or not result.answer.strip() or not result.sources or not set(result.sources) <= valid:
            result = refusal()
    return (result, usage) if return_usage else result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--offline", action="store_true", help="local extractive answer, no API key")
    args = parser.parse_args()
    try:
        print(ask(args.question, args.offline).model_dump_json(indent=2))
    except Exception as exc:
        # Do not print provider exceptions that might contain request credentials.
        parser.exit(1, f"Unable to answer ({type(exc).__name__}). Check API access or try --offline.\n")
