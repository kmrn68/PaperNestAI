
import re
from pathlib import Path

import fitz
import requests

MODEL = "qwen2.5:3b"
PAPERS_DIR = Path(__file__).resolve().parents[1] / "papers"
OLLAMA_URL = "http://localhost:11434/api/generate"


def extract_pdf_pages(pdf_path):
    """Return readable text with the original PDF page numbers."""
    pages = []

    with fitz.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()
            if text:
                pages.append({
                    "file": pdf_path.name,
                    "page": page_number,
                    "text": text,
                })

    return pages


def words(text):
    # Unicode-aware tokenization, including Persian characters.
    return re.findall(r"[^\W_]+", text.lower(), flags=re.UNICODE)


def retrieve(question, pages, limit=5):
    """Simple lexical retrieval; semantic search comes later."""
    query_words = set(words(question))

    if not query_words:
        return []

    results = []

    for item in pages:
        text_words = words(item["text"])
        text_set = set(text_words)
        overlap = len(query_words & text_set)

        if overlap == 0:
            continue

        # Prefer pages covering more of the question's distinct words.
        score = overlap / (len(query_words) ** 0.5)
        results.append((score, item))

    results.sort(key=lambda result: result[0], reverse=True)
    return [item for _, item in results[:limit]]


def load_papers():
    PAPERS_DIR.mkdir(parents=True, exist_ok=True)
    pages = []

    for pdf_path in sorted(PAPERS_DIR.glob("*.pdf")):
        try:
            extracted = extract_pdf_pages(pdf_path)
            pages.extend(extracted)
            print(f"Read {pdf_path.name}: {len(extracted)} text pages")
        except Exception as exc:
            print(f"Could not read {pdf_path.name}: {exc}")

    return pages


def answer_question(question, pages):
    sources = retrieve(question, pages)

    if not sources:
        print(
            "\nI couldn't find a relevant text page. "
            "Try another question or check that your PDFs contain selectable text."
        )
        return

    context_parts = []

    for index, source in enumerate(sources, start=1):
        context_parts.append(
            f"[Source {index}: {source['file']}, page {source['page']}]\n"
            f"{source['text'][:5000]}"
        )

    context = "\n\n".join(context_parts)

    prompt = f"""You are PaperNest AI, a careful research assistant.

Answer in the same language as the user's question.
Use only the supplied document excerpts.
If the excerpts do not contain enough evidence, say so clearly.
Cite supporting claims using the exact source labels, for example [Source 1].
Never invent citations or page numbers.

DOCUMENT EXCERPTS:
{context}

USER QUESTION:
{question}

ANSWER:"""

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.1},
            },
            timeout=300,
        )
        response.raise_for_status()
        data = response.json()

        print("\n--- PaperNest AI answer ---\n")
        print(data.get("response", "").strip())

        print("\n--- Retrieved sources ---")
        for index, source in enumerate(sources, start=1):
            print(
                f"[Source {index}] "
                f"{source['file']} — PDF page {source['page']}"
            )

    except requests.RequestException as exc:
        print(f"\nCould not contact Ollama: {exc}")
        print("Make sure Ollama is installed and running.")


def main():
    print("PaperNest AI — Local PDF Research Assistant")
    print(f"PDF folder: {PAPERS_DIR}")

    pages = load_papers()

    if not pages:
        print("\nNo readable PDF text found.")
        print("Place one or more text-based PDFs in the papers folder.")
        return

    print(f"\nLoaded {len(pages)} pages.")
    print("Ask a question, or type /exit to quit.\n")

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if question.lower() in {"/exit", "/quit"}:
            print("Goodbye!")
            break

        if question:
            answer_question(question, pages)
            print()


if __name__ == "__main__":
    main()
