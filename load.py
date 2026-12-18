

from pathlib import Path
from pypdf import PdfReader


def load(folder):
    docs = []

    for path in Path(folder).iterdir():

        if path.suffix in (".txt", ".md"):
            docs.append({
                "source": path.name,
                "text": path.read_text(encoding="utf-8")
            })

        elif path.suffix == ".pdf":
            for i, page in enumerate(
                PdfReader(path).pages, start=1
            ):
                docs.append({
                    "source": f"{path.name} p{i}",
                    "text": page.extract_text() or ""
                })

    return docs


if __name__ == "__main__":
    documents = load("docs")
    print(f"Loaded {len(documents)} documents")