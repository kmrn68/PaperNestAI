# PaperNest AI

Ask questions about your own research papers and get short answers with citations, using a language model that runs on your computer.

![PaperNest AI main window](assets/screenshot.png)

## What it does

- Indexes a folder of **PDF and Word (.docx)** papers, with a per-file cache so unchanged files are not processed again.
- Finds relevant passages with **multilingual semantic search** (sentence-transformers).
- Writes an answer with a **local model through [Ollama](https://ollama.com)** and cites the file and page it came from (the passage number, for Word files).
- **Checks the draft against the source text** before showing it. If the draft cannot be verified, the app quotes the relevant passage or says that it has no answer.
- Built with **Persian and English** documents in mind, with interface messages for Persian, English and Portuguese questions.

## How it works

```mermaid
flowchart LR
    A[PDF / DOCX] --> B[Extract and chunk]
    B --> C[Embed and cache]
    Q[Question] --> D[Semantic search]
    C --> D
    D --> E[Model selects<br>evidence sentences]
    E --> F[Model drafts<br>a cited answer]
    F --> G{Supported by<br>the evidence?}
    G -->|yes| H[Answer with sources]
    G -->|no, after a retry| I[Verified sentences only,<br>a quoted excerpt,<br>or no answer]
```

The model is treated as untrusted: it picks evidence and proposes wording, while deterministic code screens the evidence and validates citations, numbers and support.

## Requirements

- Python 3.10 or newer (developed with Python 3.13)
- [Ollama](https://ollama.com) with the `qwen2.5:3b` model
- An internet connection for installation and for the first run, which downloads the embedding model

## Installation

```bash
git clone https://github.com/kmrn68/PaperNestAI.git
cd PaperNestAI

python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
ollama pull qwen2.5:3b
```

## Usage

Make sure Ollama is running, then start the app:

```bash
python papernest_gui.py
```

1. Click **Choose folder** and pick a folder with your papers.
2. Wait for indexing to finish. The first run also downloads the embedding model.
3. Type a question. Tick **Show sources** to see the passages behind the answer.

There is also a command-line version:

```bash
python papernest_engine.py path/to/papers "How large was the sample?"
```

## Privacy

- Your documents and questions are processed on your computer. The engine only talks to Ollama on `localhost`.
- The embedding model is downloaded from Hugging Face, and the Hugging Face library may contact its servers when the model loads. The command-line version has an `--offline` flag to prevent this once the model is cached.
- The index cache and the debug trace of the last answer contain text from your documents. They are stored in your user folder (`%LOCALAPPDATA%\PaperNestAI` on Windows, under `~/.cache` on macOS and Linux), outside the project.

## Tests

```bash
python -m unittest test_engine test_grounding test_render test_gui
```

323 tests. They do not need Ollama or the embedding model: both are replaced by test doubles. This means they cover the pipeline logic and do not measure answer quality.

## Known limitations

- Scanned PDFs without a text layer are not read (no OCR).
- Verification is mostly lexical. It catches many unsupported statements, but a wrong answer can still pass. Check important claims against the cited source.
- A checked, written answer needs the question and the document to use the same script. Otherwise the relevant passages are quoted.
- Protection against prompt injection from documents is partial. Be careful with PDFs you do not trust.

See [CHANGELOG.md](CHANGELOG.md) for recent changes and further known issues.

## Status

Personal project under active development. Early prototypes are kept in [`legacy/`](legacy/).

## License

[GNU Affero General Public License v3.0](LICENSE). PaperNest uses [PyMuPDF](https://github.com/pymupdf/PyMuPDF), which is AGPL-licensed.
