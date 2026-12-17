
from pathlib import Path

import fitz
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# PaperNest AI: multilingual semantic search
FOLDER = Path(__file__).resolve().parents[1] / "papers"
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
TOP_K = 5

print("Loading multilingual embedding model...")
model = SentenceTransformer(MODEL_NAME)

print("Reading PDFs...")
pages = []

for pdf_path in sorted(FOLDER.glob("*.pdf")):
    try:
        with fitz.open(pdf_path) as pdf:
            for page_number, page in enumerate(pdf, start=1):
                text = page.get_text("text").strip()

                if len(text) > 40:
                    pages.append({
                        "text": text,
                        "file": pdf_path.name,
                        "page": page_number,
                    })
    except Exception as exc:
        print(f"Could not read {pdf_path.name}: {exc}")

print(f"Loaded {len(pages)} readable pages.")

if not pages:
    raise RuntimeError(f"No readable PDF pages found in {FOLDER}")

print("Creating semantic index...")
page_texts = [p["text"] for p in pages]

page_embeddings = model.encode(
    page_texts,
    normalize_embeddings=True,
    show_progress_bar=True,
)

print("Semantic index ready!")


def search_documents(question, top_k=TOP_K):
    query_embedding = model.encode(
        [question],
        normalize_embeddings=True,
    )

    scores = cosine_similarity(query_embedding, page_embeddings)[0]
    best_indices = scores.argsort()[::-1][:top_k]

    print(f"\nQuestion: {question}")
    print("\n--- Retrieved sources ---")

    for rank, index in enumerate(best_indices, start=1):
        result = pages[index]

        print(
            f"\n[{rank}] {result['file']} — "
            f"PDF page {result['page']}"
        )
        print(f"Similarity: {scores[index]:.3f}")
        print(result["text"][:1000])


print("\nPaperNest AI semantic search is ready.")
print("Type a question in Persian, English, or Portuguese.")
print("Type /exit to stop.")

while True:
    try:
        question = input("\nYour question: ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\nExiting PaperNest AI.")
        break

    if question.lower() in {"/exit", "exit", "quit"}:
        break

    if question:
        search_documents(question)
