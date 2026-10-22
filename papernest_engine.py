"""PaperNest AI engine: local PDF indexing, semantic search and Ollama answers.

Everything here runs on the user's computer. There is no GUI code in this
module, and the heavy embedding library is imported only when the embedding
model is first used.

Typical use:

    embedder = SentenceEmbedder()                  # model loads on first use
    index = build_index(r"C:\\papers", embedder)   # extract, chunk, embed, cache
    answer = answer_question("What is the main goal?", index, embedder)
    print(answer.text)
    for result in answer.sources:
        print(result.chunk.file, result.chunk.page)

Page numbers are the physical PDF page numbers (1 = first page), not the page
labels printed on the page.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence
from urllib.parse import urlparse

import numpy as np
import requests

try:  # Recent PyMuPDF releases expose the "pymupdf" name; older ones only "fitz".
    import pymupdf as fitz
except ImportError:  # pragma: no cover - depends on the installed version
    import fitz


# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------

EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
OLLAMA_MODEL = "qwen2.5:3b"
OLLAMA_URL = "http://localhost:11434/api/generate"

CHUNK_SIZE = 700          # approximate characters per chunk
CHUNK_OVERLAP = 100       # characters shared by neighbouring chunks
MIN_PAGE_CHARS = 40       # pages with less text are treated as empty
CACHE_FORMAT_VERSION = 1  # bump to invalidate every existing cache file

_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
_CONNECT_TIMEOUT = 5      # seconds to wait for Ollama to accept a connection


# --------------------------------------------------------------------------
# Data types
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Chunk:
    """A piece of text linked to the PDF page it came from."""

    text: str
    file: str         # path relative to the indexed folder, with "/" separators
    page: int         # 1-based PDF page number
    chunk_index: int  # position of this chunk within its page (0-based)


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float      # cosine similarity, higher is better


@dataclass
class Index:
    """Searchable collection of chunks and their embedding vectors."""

    chunks: list[Chunk] = field(default_factory=list)
    embeddings: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 0), dtype=np.float32)
    )
    errors: list[tuple[str, str]] = field(default_factory=list)  # (file, message)
    no_text_files: list[str] = field(default_factory=list)       # scanned? needs OCR
    model_name: str = ""
    cache_hits: int = 0
    cache_misses: int = 0

    def __len__(self) -> int:
        return len(self.chunks)


@dataclass(frozen=True)
class Answer:
    text: str
    sources: list[SearchResult]


class OllamaError(RuntimeError):
    """Ollama could not be reached or did not return a usable answer."""


ProgressCallback = Callable[[int, int, str], None]


# --------------------------------------------------------------------------
# Text extraction and chunking
# --------------------------------------------------------------------------

def clean_text(text: str) -> str:
    """Collapse all whitespace runs to single spaces.

    Zero-width non-joiners (common in Persian) are not whitespace and are kept.
    """
    return re.sub(r"\s+", " ", text.replace("\x00", " ")).strip()


def split_text(
    text: str,
    max_chars: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """Split text into chunks of at most ``max_chars`` characters.

    Chunks end at a space when one is available in the second half of the
    window, and each chunk starts about ``overlap`` characters before the end
    of the previous one (moved forward to a word start).
    """
    if max_chars < 1:
        raise ValueError("max_chars must be at least 1")
    if overlap < 0 or overlap >= max_chars:
        raise ValueError("overlap must be >= 0 and smaller than max_chars")

    text = clean_text(text)
    if not text:
        return []

    chunks: list[str] = []
    length = len(text)
    start = 0

    while start < length:
        end = min(start + max_chars, length)

        if end < length:
            cut = text.rfind(" ", start + max_chars // 2, end + 1)
            if cut > start:
                end = cut

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= length:
            break

        next_start = max(end - overlap, start + 1)  # always move forward
        if text[next_start - 1] != " ":
            space = text.find(" ", next_start, end)
            if space != -1:
                next_start = space + 1  # begin on a whole word
        start = next_start

    return chunks


def extract_pdf_pages(
    pdf_path: Path | str,
    min_chars: int = MIN_PAGE_CHARS,
) -> list[tuple[int, str]]:
    """Return ``(page_number, text)`` for every page that has readable text."""
    pages: list[tuple[int, str]] = []

    with fitz.open(str(pdf_path)) as pdf:
        if pdf.needs_pass:
            raise ValueError("PDF is password-protected")

        for page_number, page in enumerate(pdf, start=1):
            text = clean_text(page.get_text("text"))
            if len(text) >= min_chars:
                pages.append((page_number, text))

    return pages


def chunk_pdf(
    pdf_path: Path | str,
    display_name: Optional[str] = None,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[Chunk]:
    """Extract a PDF and split every page into chunks that keep file and page."""
    name = display_name or Path(pdf_path).name
    chunks: list[Chunk] = []

    for page_number, text in extract_pdf_pages(pdf_path):
        for position, piece in enumerate(split_text(text, chunk_size, overlap)):
            chunks.append(Chunk(piece, name, page_number, position))

    return chunks


def find_pdfs(folder: Path | str) -> list[Path]:
    """Find PDFs below ``folder``, skipping hidden folders such as .git or .venv."""
    folder = Path(folder)
    found: list[Path] = []

    for root, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d != "__pycache__"]
        for name in files:
            if name.lower().endswith(".pdf") and not name.startswith("."):
                found.append(Path(root) / name)

    return sorted(found, key=lambda p: p.relative_to(folder).as_posix().casefold())


# --------------------------------------------------------------------------
# Embeddings
# --------------------------------------------------------------------------

def _apply_offline_env() -> None:
    """Stop Hugging Face libraries from contacting the network.

    Must run before sentence-transformers is first imported in the process.
    """
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"


class SentenceEmbedder:
    """Lazy wrapper around a local SentenceTransformer model (CPU only).

    Nothing is imported or downloaded until the first call. With
    ``offline=True`` the model must already be in the local cache.
    """

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL,
        *,
        offline: bool = False,
        batch_size: int = 32,
    ) -> None:
        self.name = model_name
        self.batch_size = batch_size
        self._model = None
        if offline:
            _apply_offline_env()

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.name, device="cpu")
        return self._model

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        texts = list(texts)
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)

        vectors = self._load().encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32)


def _unit_rows(vectors) -> np.ndarray:
    """Return float32 vectors scaled to length 1, one row per text."""
    array = np.asarray(vectors, dtype=np.float32)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return array / norms


# --------------------------------------------------------------------------
# Cache (one .npz file per PDF)
# --------------------------------------------------------------------------

def default_cache_dir() -> Path:
    """Per-user cache folder, outside the project so it is never committed."""
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "PaperNestAI" / "cache"
    return Path.home() / ".cache" / "papernestai"


def _cache_path(cache_dir: Path, pdf_path: Path) -> Path:
    key_source = os.path.normcase(str(pdf_path.resolve()))
    key = hashlib.sha1(key_source.encode("utf-8", errors="surrogatepass")).hexdigest()
    return Path(cache_dir) / f"{key}.npz"


def _cache_signature(
    pdf_path: Path, model_name: str, chunk_size: int, overlap: int
) -> dict:
    """Everything that must match for a cached entry to be reused."""
    stat = pdf_path.stat()
    return {
        "version": CACHE_FORMAT_VERSION,
        "model": model_name,
        "chunk_size": chunk_size,
        "overlap": overlap,
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def _load_cache(path: Path, signature: dict):
    """Return ``(chunk_records, embeddings)`` or None when missing/stale/corrupt."""
    if not path.is_file():
        return None

    try:
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            embeddings = np.asarray(data["embeddings"], dtype=np.float32)

        records = meta["chunks"]
        if any(meta.get(key) != value for key, value in signature.items()):
            return None
        if embeddings.shape[0] != len(records):
            return None
        return records, embeddings
    except Exception:
        return None  # unreadable cache entries are simply rebuilt


def _save_cache(
    path: Path, signature: dict, chunks: list[Chunk], embeddings: np.ndarray
) -> None:
    """Write a cache entry atomically. Failure only costs speed, never results."""
    meta = dict(signature)
    meta["chunks"] = [[c.text, c.page, c.chunk_index] for c in chunks]
    temporary = path.parent / f"{path.stem}.tmp.npz"

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(temporary, "wb") as handle:
            np.savez(
                handle,
                embeddings=embeddings,
                meta=np.array(json.dumps(meta, ensure_ascii=False)),
            )
        os.replace(temporary, path)
    except OSError:
        try:
            temporary.unlink()
        except OSError:
            pass


# --------------------------------------------------------------------------
# Indexing and search
# --------------------------------------------------------------------------

def build_index(
    folder: Path | str,
    embedder,
    *,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
    cache_dir: Optional[Path | str] = None,
    use_cache: bool = True,
    progress: Optional[ProgressCallback] = None,
) -> Index:
    """Index every PDF below ``folder``.

    ``embedder`` is a callable taking a list of texts and returning a 2-D array
    of vectors; it may also have a ``name`` attribute that identifies the model
    (used to invalidate the cache when the model changes).

    A PDF that cannot be read is recorded in ``Index.errors`` and skipped.
    ``progress(done, total, current_file)`` is called before each file and once
    more at the end with ``done == total`` and an empty file name.
    """
    folder = Path(folder).expanduser().resolve()
    if not folder.is_dir():
        raise NotADirectoryError(f"Folder does not exist: {folder}")

    model_name = getattr(embedder, "name", EMBEDDING_MODEL)

    if not use_cache:
        cache_root = None
    elif cache_dir is not None:
        cache_root = Path(cache_dir)
    else:
        cache_root = default_cache_dir()

    pdfs = find_pdfs(folder)
    index = Index(model_name=model_name)
    blocks: list[np.ndarray] = []

    for number, pdf_path in enumerate(pdfs):
        display = pdf_path.relative_to(folder).as_posix()
        if progress:
            progress(number, len(pdfs), display)

        try:
            chunks, vectors, from_cache = _index_one_pdf(
                pdf_path, display, embedder, model_name,
                chunk_size, overlap, cache_root,
            )
        except Exception as exc:
            index.errors.append((display, str(exc) or type(exc).__name__))
            continue

        if from_cache:
            index.cache_hits += 1
        else:
            index.cache_misses += 1

        if not chunks:
            index.no_text_files.append(display)
            continue

        index.chunks.extend(chunks)
        blocks.append(vectors)

    if blocks:
        index.embeddings = np.vstack(blocks).astype(np.float32, copy=False)
    if progress:
        progress(len(pdfs), len(pdfs), "")

    return index


def _index_one_pdf(
    pdf_path: Path,
    display: str,
    embedder,
    model_name: str,
    chunk_size: int,
    overlap: int,
    cache_root: Optional[Path],
) -> tuple[list[Chunk], np.ndarray, bool]:
    """Return ``(chunks, unit_vectors, loaded_from_cache)`` for one PDF."""
    cache_file = None
    signature = None

    if cache_root is not None:
        signature = _cache_signature(pdf_path, model_name, chunk_size, overlap)
        cache_file = _cache_path(cache_root, pdf_path)
        cached = _load_cache(cache_file, signature)
        if cached is not None:
            records, vectors = cached
            chunks = [Chunk(text, display, page, position)
                      for text, page, position in records]
            return chunks, vectors, True

    chunks = chunk_pdf(pdf_path, display, chunk_size, overlap)

    if chunks:
        vectors = _unit_rows(embedder([c.text for c in chunks]))
        if vectors.shape[0] != len(chunks):
            raise RuntimeError("The embedding model returned the wrong number of vectors")
    else:
        vectors = np.zeros((0, 0), dtype=np.float32)

    if cache_file is not None:
        _save_cache(cache_file, signature, chunks, vectors)

    return chunks, vectors, False


def search(
    index: Index,
    question: str,
    embedder,
    top_k: int = 5,
    min_score: Optional[float] = None,
) -> list[SearchResult]:
    """Return the ``top_k`` chunks most similar to ``question``, best first."""
    question = clean_text(question)
    if not question or top_k < 1 or len(index.chunks) == 0:
        return []

    query = _unit_rows(embedder([question]))[0]
    scores = index.embeddings @ query
    order = np.argsort(-scores, kind="stable")[:top_k]

    results = [SearchResult(index.chunks[i], float(scores[i])) for i in order]
    if min_score is not None:
        results = [r for r in results if r.score >= min_score]
    return results


# --------------------------------------------------------------------------
# Prompt and Ollama
# --------------------------------------------------------------------------

def build_prompt(question: str, results: Sequence[SearchResult]) -> str:
    """Build the grounded-answer prompt. Sources are numbered from 1."""
    if not results:
        raise ValueError("Cannot build a prompt without any source passages")

    excerpts = []
    for number, result in enumerate(results, start=1):
        chunk = result.chunk
        excerpts.append(
            f"[Source {number}: {chunk.file}, page {chunk.page}]\n{chunk.text}"
        )

    context = "\n\n".join(excerpts)

    return f"""You are PaperNest AI, a careful research assistant.

Answer in the same language as the user's question, even if the excerpts are in another language.
Use only the supplied document excerpts.
If the excerpts do not contain enough evidence, say so clearly.
Cite supporting claims using the exact source labels, for example [Source 1].
Never invent citations or page numbers.

DOCUMENT EXCERPTS:
{context}

USER QUESTION:
{question.strip()}

ANSWER:"""


def _http_post(url: str, payload: dict, timeout):
    """POST JSON without reading proxy settings from the environment.

    Ollama runs on this computer, so the request must never go through a
    corporate or system proxy.
    """
    with requests.Session() as session:
        session.trust_env = False
        return session.post(url, json=payload, timeout=timeout)


def _error_detail(response) -> str:
    try:
        data = response.json()
        if isinstance(data, dict) and data.get("error"):
            return str(data["error"])
    except ValueError:
        pass
    return str(getattr(response, "text", "") or "no details")[:300]


def call_ollama(
    prompt: str,
    *,
    model: str = OLLAMA_MODEL,
    url: str = OLLAMA_URL,
    timeout: float = 300,
    temperature: float = 0.1,
    num_ctx: int = 4096,
) -> str:
    """Send ``prompt`` to a local Ollama server and return its answer text.

    Only local addresses are accepted, so document text cannot be sent to a
    remote server by mistake.
    """
    host = urlparse(url).hostname
    if host not in _LOCAL_HOSTS:
        raise ValueError(f"Refusing to send documents to a non-local address: {url}")

    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": temperature, "num_ctx": num_ctx},
    }

    try:
        response = _http_post(url, payload, (_CONNECT_TIMEOUT, timeout))
    except requests.RequestException as exc:
        raise OllamaError(
            f"Could not contact Ollama at {url}: {exc}. "
            "Make sure Ollama is installed and running."
        ) from exc

    if response.status_code != 200:
        raise OllamaError(
            f"Ollama returned HTTP {response.status_code}: {_error_detail(response)}"
        )

    try:
        data = response.json()
    except ValueError as exc:
        raise OllamaError("Ollama returned an unreadable response.") from exc

    text = str(data.get("response", "")).strip() if isinstance(data, dict) else ""
    if not text:
        raise OllamaError("Ollama returned an empty answer.")
    return text


def answer_question(
    question: str,
    index: Index,
    embedder,
    *,
    top_k: int = 5,
    min_score: Optional[float] = None,
    model: str = OLLAMA_MODEL,
    url: str = OLLAMA_URL,
) -> Answer:
    """Retrieve passages, ask the local model, and return text plus sources."""
    results = search(index, question, embedder, top_k=top_k, min_score=min_score)

    if not results:
        return Answer(
            "No relevant passages were found in the indexed documents.", []
        )

    prompt = build_prompt(question, results)
    return Answer(call_ollama(prompt, model=model, url=url), results)


# --------------------------------------------------------------------------
# Small command-line check (not used by the GUI)
# --------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="PaperNest AI engine check")
    parser.add_argument("folder", help="folder containing PDF files")
    parser.add_argument("question", nargs="?", help="ask once; omit for a prompt loop")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--no-llm", action="store_true", help="show passages only")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--offline", action="store_true",
                        help="never contact Hugging Face (model must be cached)")
    args = parser.parse_args(argv)

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    embedder = SentenceEmbedder(offline=args.offline)

    def show_progress(done: int, total: int, name: str) -> None:
        if name:
            print(f"[{done + 1}/{total}] {name}")

    print("Indexing (the embedding model loads on first use)...")
    index = build_index(
        args.folder, embedder,
        use_cache=not args.no_cache, progress=show_progress,
    )
    print(f"{len(index)} chunks | cache hits {index.cache_hits}, "
          f"misses {index.cache_misses}")
    for name, message in index.errors:
        print(f"  could not read {name}: {message}")
    for name in index.no_text_files:
        print(f"  no extractable text (scanned?): {name}")

    def ask(question: str) -> None:
        if args.no_llm:
            for rank, result in enumerate(
                search(index, question, embedder, top_k=args.top_k), start=1
            ):
                chunk = result.chunk
                print(f"\n[{rank}] {chunk.file} - PDF page {chunk.page} "
                      f"(score {result.score:.3f})\n{chunk.text[:400]}")
            return

        try:
            answer = answer_question(question, index, embedder, top_k=args.top_k)
        except OllamaError as exc:
            print(f"\n{exc}")
            return

        print(f"\n{answer.text}\n\n--- Sources ---")
        for rank, result in enumerate(answer.sources, start=1):
            print(f"[Source {rank}] {result.chunk.file} - PDF page "
                  f"{result.chunk.page} (score {result.score:.3f})")

    if args.question:
        ask(args.question)
        return 0

    while True:
        try:
            question = input("\nYour question (/exit to quit): ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in {"/exit", "/quit"}:
            break
        if question:
            ask(question)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
