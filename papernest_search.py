
from pathlib import Path
import fitz
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

PAPER_FOLDER = Path(r"C:\Users\Kamran\PaperNestAI\papers")


def clean_text(text):
    return re.sub(r"\s+", " ", text).strip()


def read_pdf_pages(folder):
    documents = []

    for pdf_path in folder.glob("*.pdf"):
        try:
            with fitz.open(pdf_path) as pdf:
                for page_number, page in enumerate(pdf, start=1):
                    text = clean_text(page.get_text("text"))

                    if len(text) >= 40:
                        documents.append({
                            "text": text,
                            "file": pdf_path.name,
                            "page": page_number,
                        })

        except Exception as error:
            print(f"Could not read {pdf_path.name}: {error}")

    return documents


def search_documents(question, documents, top_k=5):
    if not documents:
        return []

    texts = [doc["text"] for doc in documents]

    vectorizer = TfidfVectorizer(
    lowercase=True,
    analyzer="char",
    ngram_range=(2, 5),
    max_features=200000,
    sublinear_tf=True,
    )

    matrix = vectorizer.fit_transform(texts)
    query_vector = vectorizer.transform([question])
    scores = cosine_similarity(query_vector, matrix).ravel()

    best_indices = scores.argsort()[::-1][:top_k]

    return [
        {
            **documents[i],
            "score": float(scores[i]),
        }
        for i in best_indices
        if scores[i] > 0
    ]


if __name__ == "__main__":
    print("PaperNest AI — Document Search")
    print(f"Folder: {PAPER_FOLDER}")

    docs = read_pdf_pages(PAPER_FOLDER)
    print(f"Loaded {len(docs)} PDF pages.")

    while True:
        question = input("\nYour question (or /exit): ").strip()

        if question.lower() == "/exit":
            break

        if not question:
            continue

        results = search_documents(question, docs)

        if not results:
            print("No matching text found.")
            continue

        for rank, result in enumerate(results, start=1):
            print(f"\n[{rank}] {result['file']} — page {result['page']}")
            print(f"Relevance: {result['score']:.3f}")
            print(result["text"][:1200])
