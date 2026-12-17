
from pathlib import Path
from dataclasses import dataclass
import re
import fitz
from docx import Document as WordDocument
from openpyxl import load_workbook
from pptx import Presentation
from bs4 import BeautifulSoup
from striprtf.striprtf import rtf_to_text
from odf.opendocument import load as load_odf
from odf import text as odf_text
from ebooklib import epub, ITEM_DOCUMENT


SUPPORTED_EXTENSIONS = {
    ".pdf", ".docx", ".txt", ".md",
    ".xlsx", ".pptx", ".html", ".htm",
    ".rtf", ".odt", ".epub"
}


@dataclass
class DocumentChunk:
    text: str
    source: str
    location: str
    chunk_id: int


def clean_text(text):
    """Normalize whitespace without changing the language."""
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_text(text, max_chars=1200, overlap=150):
    """Split long text into overlapping chunks."""
    text = clean_text(text)

    if not text:
        return []

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + max_chars, len(text))

        if end < len(text):
            boundary = text.rfind(" ", start + max_chars // 2, end)
            if boundary > start:
                end = boundary

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= len(text):
            break

        start = max(start + 1, end - overlap)

    return chunks


def extract_units(path):
    """
    Return (location, text) pairs.
    PDF locations are page numbers; PPTX locations are slide numbers.
    """
    ext = path.suffix.lower()

    if ext == ".pdf":
        with fitz.open(path) as pdf:
            for i, page in enumerate(pdf, start=1):
                yield f"PDF page {i}", page.get_text("text")

    elif ext == ".docx":
        doc = WordDocument(path)
        text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())

        for table in doc.tables:
            for row in table.rows:
                text += "\n" + " | ".join(cell.text for cell in row.cells)

        yield "Word document (page numbers unavailable)", text

    elif ext in {".txt", ".md"}:
        yield "Text file", path.read_text(encoding="utf-8-sig", errors="replace")

    elif ext == ".xlsx":
        workbook = load_workbook(path, read_only=True, data_only=True)

        try:
            for sheet in workbook.worksheets:
                lines = []
                for row in sheet.iter_rows(values_only=True):
                    values = [str(v) for v in row if v is not None]
                    if values:
                        lines.append(" | ".join(values))

                yield f"Sheet: {sheet.title}", "\n".join(lines)
        finally:
            workbook.close()

    elif ext == ".pptx":
        presentation = Presentation(path)

        for i, slide in enumerate(presentation.slides, start=1):
            parts = []
            for shape in slide.shapes:
                if getattr(shape, "has_text_frame", False):
                    if shape.text.strip():
                        parts.append(shape.text)

                if getattr(shape, "has_table", False):
                    for row in shape.table.rows:
                        parts.append(" | ".join(cell.text for cell in row.cells))

            yield f"Slide {i}", "\n".join(parts)

    elif ext in {".html", ".htm"}:
        html = path.read_text(encoding="utf-8", errors="replace")
        soup = BeautifulSoup(html, "html.parser")

        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()

        yield "HTML document", soup.get_text(separator="\n")

    elif ext == ".rtf":
        raw = path.read_text(encoding="utf-8", errors="replace")
        yield "RTF document (page numbers unavailable)", rtf_to_text(raw)

    elif ext == ".odt":
        document = load_odf(str(path))
        paragraphs = document.getElementsByType(odf_text.P)
        text = "\n".join(
            "".join(node.data for node in p.childNodes
                    if getattr(node, "data", None) is not None)
            for p in paragraphs
        )
        yield "ODT document (page numbers unavailable)", text

    elif ext == ".epub":
        book = epub.read_epub(str(path))

        for i, item in enumerate(book.get_items_of_type(ITEM_DOCUMENT), start=1):
            soup = BeautifulSoup(item.get_content(), "html.parser")
            yield f"EPUB section {i}", soup.get_text(separator="\n")


def index_folder(folder, max_chars=1200, overlap=150):
    """
    Read supported documents recursively and return searchable text chunks.
    This first version creates an in-memory index, not a persistent database.
    """
    folder = Path(folder).expanduser().resolve()

    if not folder.is_dir():
        raise NotADirectoryError(f"Folder does not exist: {folder}")

    chunks = []
    errors = []
    chunk_id = 0

    files = sorted(
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    for path in files:
        try:
            for location, text in extract_units(path):
                for piece in split_text(text, max_chars, overlap):
                    chunks.append(
                        DocumentChunk(
                            text=piece,
                            source=str(path.relative_to(folder)),
                            location=location,
                            chunk_id=chunk_id
                        )
                    )
                    chunk_id += 1

        except Exception as exc:
            errors.append((str(path), str(exc)))

    return chunks, errors


def main():
    folder = Path(__file__).resolve().parent / "papers"

    print("PaperNest AI — Document Reader")
    print(f"Folder: {folder}")
    print("Reading documents...\n")

    try:
        chunks, errors = index_folder(folder)
    except Exception as exc:
        print(f"Could not read folder: {exc}")
        return

    print(f"Created {len(chunks)} text chunks.")

    if chunks:
        print("\nFirst extracted chunk:")
        print("-" * 60)
        print(chunks[0].text[:1000])
        print("-" * 60)
        print(f"Source: {chunks[0].source}")
        print(f"Location: {chunks[0].location}")

    if errors:
        print(f"\nFiles with errors: {len(errors)}")
        for filename, message in errors:
            print(f"- {filename}: {message}")

    if not chunks:
        print("No text was extracted. Check the papers folder and file formats.")


if __name__ == "__main__":
    main()
