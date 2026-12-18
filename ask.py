import os
import sys

from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel
from retrieve import retrieve
from prompt import build

load_dotenv()


class Answer(BaseModel):
    answer: str
    sources: list[str]
    found: bool


def ask(question):

    hits = retrieve(question)

    if not hits or hits[0]["score"] < 0.3:
        return Answer(
            answer="I don't know.",
            sources=[],
            found=False
        )

    client = genai.Client(
        api_key=os.environ["GEMINI_API_KEY"]
    )

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=build(question, hits),
        config={
            "response_mime_type": "application/json",
            "response_schema": Answer
        }
    )

    result = Answer.model_validate_json(response.text)

    valid_ids = {h["id"] for h in hits}

    if not result.found or not result.sources or any(
        s not in valid_ids for s in result.sources
    ):
        return Answer(
            answer="I don't know.",
            sources=[],
            found=False
        )

    return result


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit('Usage: uv run ask.py "question"')

    result = ask(" ".join(sys.argv[1:]))
    print(result.model_dump_json(indent=2))