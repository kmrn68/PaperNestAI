"""Unit tests for papernest_engine.

Run from the project folder with:

    C:\\Users\\Kamran\\anaconda3\\python.exe -m unittest test_engine -v

The tests never download a model, never start the GUI and never contact Ollama:
the embedding model is replaced by a small fake and the HTTP call is mocked.
"""

import os
import re
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest import mock

import numpy as np
import requests

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    import fitz

import papernest_engine as engine
from papernest_engine import Chunk, Index, SearchResult


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

PLANTS = (
    "Photosynthesis lets green plants turn sunlight into sugar. Chlorophyll "
    "in the leaves absorbs light energy while the roots take up water."
)
VOLCANO = (
    "A volcano erupts when magma rises through the crust. Lava, ash and gas "
    "escape from the vent and the crater fills with molten rock."
)
OCEAN = (
    "Ocean tides are caused by the gravity of the moon. Waves, currents and "
    "salt water shape the coastline of every continent."
)


class FakeEmbedder:
    """Deterministic bag-of-words embedder. Counts what it is asked to embed."""

    def __init__(self, name="fake-embedder", dim=1024):
        self.name = name
        self.dim = dim
        self.calls = []

    def __call__(self, texts):
        texts = list(texts)
        self.calls.append(texts)
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in re.findall(r"\w+", text.lower()):
                vectors[row, zlib.crc32(token.encode("utf-8")) % self.dim] += 1.0
        return vectors

    @property
    def texts_embedded(self):
        return sum(len(batch) for batch in self.calls)


class FakeResponse:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self):
        if self._payload is None:
            raise ValueError("no JSON body")
        return self._payload


def write_pdf(path, pages):
    """Create a PDF with one page per string. An empty string gives a blank page."""
    document = fitz.open()
    try:
        for text in pages:
            page = document.new_page()
            if text:
                remaining = page.insert_textbox(
                    fitz.Rect(50, 50, 550, 780), text, fontsize=9
                )
                if remaining < 0:
                    raise AssertionError("test text does not fit on the page")
        document.save(str(path))
    finally:
        document.close()


def make_result(text, file="a.pdf", page=1, score=0.5, index=0):
    return SearchResult(Chunk(text, file, page, index), score)


class TempDirTestCase(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.papers = self.root / "papers"
        self.papers.mkdir()
        self.cache = self.root / "cache"


# --------------------------------------------------------------------------
# Chunking
# --------------------------------------------------------------------------

class ChunkingTests(unittest.TestCase):
    def test_short_text_is_one_chunk(self):
        self.assertEqual(engine.split_text("Hello   world\n\nagain"), ["Hello world again"])

    def test_empty_and_blank_text_give_no_chunks(self):
        self.assertEqual(engine.split_text(""), [])
        self.assertEqual(engine.split_text(" \n\t  "), [])

    def test_long_text_respects_size_and_overlaps(self):
        words = [f"word{i:04d}" for i in range(600)]
        text = " ".join(words)
        chunks = engine.split_text(text, max_chars=700, overlap=100)

        self.assertGreater(len(chunks), 5)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 700)

        for earlier, later in zip(chunks, chunks[1:]):
            first_word = later.split(" ")[0]
            self.assertIn(first_word, earlier.split(" "), "chunks should overlap")

        covered = set(" ".join(chunks).split(" "))
        self.assertEqual(covered, set(words), "no word may be lost")

    def test_chunks_start_and_end_on_whole_words(self):
        text = " ".join(f"token{i:03d}" for i in range(300))
        valid = set(text.split(" "))
        for chunk in engine.split_text(text, max_chars=120, overlap=30):
            for word in chunk.split(" "):
                self.assertIn(word, valid)

    def test_text_without_spaces_still_terminates(self):
        text = "x" * 5000
        chunks = engine.split_text(text, max_chars=700, overlap=100)
        self.assertGreater(len(chunks), 5)
        self.assertTrue(all(len(c) <= 700 for c in chunks))
        self.assertEqual(chunks[0][:10], "x" * 10)

    def test_zero_overlap_is_allowed(self):
        text = " ".join(f"w{i}" for i in range(400))
        chunks = engine.split_text(text, max_chars=100, overlap=0)
        self.assertEqual(" ".join(chunks).split(), text.split())

    def test_invalid_arguments_raise(self):
        with self.assertRaises(ValueError):
            engine.split_text("abc", max_chars=0)
        with self.assertRaises(ValueError):
            engine.split_text("abc", max_chars=100, overlap=100)
        with self.assertRaises(ValueError):
            engine.split_text("abc", max_chars=100, overlap=-1)

    def test_persian_text_keeps_zero_width_non_joiner(self):
        sentence = "می\u200cخواهم نتیجه این پژوهش را بدانم. "
        chunks = engine.split_text(sentence * 100, max_chars=700, overlap=100)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all("\u200c" in chunk for chunk in chunks))


# --------------------------------------------------------------------------
# PDF extraction and metadata
# --------------------------------------------------------------------------

class PdfExtractionTests(TempDirTestCase):
    def test_page_numbers_are_one_based_and_blank_pages_are_skipped(self):
        pdf = self.papers / "doc.pdf"
        write_pdf(pdf, [PLANTS, "", VOLCANO])

        pages = engine.extract_pdf_pages(pdf)

        self.assertEqual([number for number, _ in pages], [1, 3])
        self.assertIn("Chlorophyll", pages[0][1])
        self.assertIn("volcano", pages[1][1])

    def test_accented_portuguese_text_is_extracted(self):
        pdf = self.papers / "pt.pdf"
        write_pdf(pdf, ["A fotossíntese transforma a luz em energia. Ação e reação nas folhas."])
        text = engine.extract_pdf_pages(pdf)[0][1]
        self.assertIn("fotossíntese", text)
        self.assertIn("Ação", text)

    def test_chunks_keep_file_page_and_order(self):
        long_page = " ".join(f"alpha{i:03d}" for i in range(300))
        pdf = self.papers / "long.pdf"
        write_pdf(pdf, [PLANTS, long_page])

        chunks = engine.chunk_pdf(pdf, "long.pdf")

        self.assertTrue(all(c.file == "long.pdf" for c in chunks))
        page_one = [c for c in chunks if c.page == 1]
        page_two = [c for c in chunks if c.page == 2]
        self.assertEqual(len(page_one), 1)
        self.assertGreater(len(page_two), 2)
        self.assertEqual([c.chunk_index for c in page_two], list(range(len(page_two))))
        self.assertTrue(all(len(c.text) <= 700 for c in chunks))
        self.assertIn("alpha000", page_two[0].text)
        self.assertNotIn("alpha299", page_two[0].text)

    def test_corrupt_pdf_raises(self):
        broken = self.papers / "broken.pdf"
        broken.write_bytes(b"this is not a pdf")
        with self.assertRaises(Exception):
            engine.extract_pdf_pages(broken)

    def test_find_pdfs_is_recursive_case_insensitive_and_skips_hidden_folders(self):
        (self.papers / "sub").mkdir()
        (self.papers / ".venv").mkdir()
        write_pdf(self.papers / "b.pdf", [PLANTS])
        write_pdf(self.papers / "sub" / "A.PDF", [VOLCANO])
        write_pdf(self.papers / ".venv" / "hidden.pdf", [OCEAN])
        (self.papers / "notes.txt").write_text("not a pdf", encoding="utf-8")

        found = [p.relative_to(self.papers).as_posix() for p in engine.find_pdfs(self.papers)]

        self.assertEqual(found, ["b.pdf", "sub/A.PDF"])


# --------------------------------------------------------------------------
# Indexing
# --------------------------------------------------------------------------

class BuildIndexTests(TempDirTestCase):
    def make_corpus(self):
        (self.papers / "sub").mkdir()
        write_pdf(self.papers / "plants.pdf", [PLANTS])
        write_pdf(self.papers / "sub" / "earth.pdf", [VOLCANO, OCEAN])

    def test_index_contains_every_page_with_relative_names(self):
        self.make_corpus()
        index = engine.build_index(self.papers, FakeEmbedder(), use_cache=False)

        self.assertEqual(len(index), 3)
        self.assertEqual(
            [(c.file, c.page) for c in index.chunks],
            [("plants.pdf", 1), ("sub/earth.pdf", 1), ("sub/earth.pdf", 2)],
        )
        self.assertEqual(index.embeddings.shape[0], 3)
        norms = np.linalg.norm(index.embeddings, axis=1)
        np.testing.assert_allclose(norms, 1.0, rtol=1e-5)

    def test_unreadable_pdf_is_reported_and_does_not_stop_indexing(self):
        write_pdf(self.papers / "good.pdf", [PLANTS])
        (self.papers / "bad.pdf").write_bytes(b"garbage")

        index = engine.build_index(self.papers, FakeEmbedder(), use_cache=False)

        self.assertEqual(len(index), 1)
        self.assertEqual([name for name, _ in index.errors], ["bad.pdf"])

    def test_pdf_without_text_is_reported(self):
        write_pdf(self.papers / "scan.pdf", [""])
        index = engine.build_index(self.papers, FakeEmbedder(), use_cache=False)
        self.assertEqual(len(index), 0)
        self.assertEqual(index.no_text_files, ["scan.pdf"])

    def test_missing_folder_raises(self):
        with self.assertRaises(NotADirectoryError):
            engine.build_index(self.root / "nope", FakeEmbedder(), use_cache=False)

    def test_progress_callback_reports_every_file_then_completion(self):
        self.make_corpus()
        events = []
        engine.build_index(
            self.papers, FakeEmbedder(), use_cache=False,
            progress=lambda done, total, name: events.append((done, total, name)),
        )
        self.assertEqual(
            events,
            [(0, 2, "plants.pdf"), (1, 2, "sub/earth.pdf"), (2, 2, "")],
        )

    def test_empty_folder_gives_empty_index(self):
        index = engine.build_index(self.papers, FakeEmbedder(), use_cache=False)
        self.assertEqual(len(index), 0)
        self.assertEqual(engine.search(index, "anything", FakeEmbedder()), [])


# --------------------------------------------------------------------------
# Cache
# --------------------------------------------------------------------------

class CacheTests(TempDirTestCase):
    def build(self, embedder, **kwargs):
        return engine.build_index(self.papers, embedder, cache_dir=self.cache, **kwargs)

    def setUp(self):
        super().setUp()
        write_pdf(self.papers / "plants.pdf", [PLANTS])
        write_pdf(self.papers / "earth.pdf", [VOLCANO, OCEAN])

    def test_second_run_reuses_cache_without_embedding(self):
        first = FakeEmbedder()
        index_one = self.build(first)
        self.assertEqual((index_one.cache_hits, index_one.cache_misses), (0, 2))
        self.assertEqual(first.texts_embedded, 3)

        second = FakeEmbedder()
        index_two = self.build(second)
        self.assertEqual((index_two.cache_hits, index_two.cache_misses), (2, 0))
        self.assertEqual(second.texts_embedded, 0)

        self.assertEqual(
            [(c.text, c.file, c.page) for c in index_one.chunks],
            [(c.text, c.file, c.page) for c in index_two.chunks],
        )
        np.testing.assert_allclose(index_one.embeddings, index_two.embeddings, rtol=1e-5)

    def test_changed_file_is_reindexed_and_others_stay_cached(self):
        self.build(FakeEmbedder())

        write_pdf(self.papers / "plants.pdf", [PLANTS + " Roots also store starch for winter."])
        embedder = FakeEmbedder()
        index = self.build(embedder)

        self.assertEqual((index.cache_hits, index.cache_misses), (1, 1))
        self.assertEqual(embedder.texts_embedded, 1)
        self.assertIn("starch", " ".join(c.text for c in index.chunks))

    def test_modification_time_change_alone_invalidates_entry(self):
        self.build(FakeEmbedder())

        path = self.papers / "plants.pdf"
        stat = path.stat()
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))

        index = self.build(FakeEmbedder())
        self.assertEqual((index.cache_hits, index.cache_misses), (1, 1))

    def test_different_model_name_invalidates_cache(self):
        self.build(FakeEmbedder(name="model-a"))
        embedder = FakeEmbedder(name="model-b")
        index = self.build(embedder)
        self.assertEqual(index.cache_hits, 0)
        self.assertEqual(embedder.texts_embedded, 3)

    def test_different_chunk_settings_invalidate_cache(self):
        self.build(FakeEmbedder())
        index = self.build(FakeEmbedder(), chunk_size=300, overlap=50)
        self.assertEqual(index.cache_hits, 0)

    def test_corrupt_cache_file_is_rebuilt(self):
        self.build(FakeEmbedder())
        for cache_file in self.cache.glob("*.npz"):
            cache_file.write_bytes(b"corrupted")

        embedder = FakeEmbedder()
        index = self.build(embedder)

        self.assertEqual(index.cache_hits, 0)
        self.assertEqual(len(index), 3)
        self.assertEqual(index.errors, [])

        again = self.build(FakeEmbedder())
        self.assertEqual(again.cache_hits, 2, "rebuilt entries must be valid again")

    def test_use_cache_false_writes_nothing(self):
        engine.build_index(self.papers, FakeEmbedder(), cache_dir=self.cache, use_cache=False)
        self.assertFalse(self.cache.exists())

    def test_no_temporary_files_are_left_behind(self):
        self.build(FakeEmbedder())
        names = [p.name for p in self.cache.iterdir()]
        self.assertEqual(len(names), 2)
        self.assertFalse(any(".tmp" in name for name in names))

    def test_default_cache_dir_is_outside_the_project(self):
        with mock.patch.dict(os.environ, {"LOCALAPPDATA": r"C:\Users\Someone\AppData\Local"}):
            path = engine.default_cache_dir()
        self.assertEqual(path.parts[-2:], ("PaperNestAI", "cache"))
        self.assertNotIn(Path(engine.__file__).parent, path.parents)


# --------------------------------------------------------------------------
# Retrieval
# --------------------------------------------------------------------------

class SearchTests(TempDirTestCase):
    def setUp(self):
        super().setUp()
        write_pdf(self.papers / "plants.pdf", [PLANTS])
        write_pdf(self.papers / "earth.pdf", [VOLCANO, OCEAN])
        self.embedder = FakeEmbedder()
        self.index = engine.build_index(self.papers, self.embedder, use_cache=False)

    def test_most_relevant_chunk_ranks_first_with_correct_source(self):
        top = engine.search(self.index, "How does chlorophyll absorb sunlight in leaves?", self.embedder)[0]
        self.assertEqual((top.chunk.file, top.chunk.page), ("plants.pdf", 1))

        top = engine.search(self.index, "Where does lava come from in a volcano crater?", self.embedder)[0]
        self.assertEqual((top.chunk.file, top.chunk.page), ("earth.pdf", 1))

        top = engine.search(self.index, "What causes ocean tides and waves?", self.embedder)[0]
        self.assertEqual((top.chunk.file, top.chunk.page), ("earth.pdf", 2))

    def test_scores_are_sorted_and_top_k_is_respected(self):
        results = engine.search(self.index, "gravity of the moon", self.embedder, top_k=2)
        self.assertEqual(len(results), 2)
        self.assertGreaterEqual(results[0].score, results[1].score)
        self.assertEqual(len(engine.search(self.index, "moon", self.embedder, top_k=10)), 3)

    def test_min_score_filters_weak_matches(self):
        results = engine.search(self.index, "gravity of the moon", self.embedder, min_score=0.4)
        self.assertEqual([(r.chunk.file, r.chunk.page) for r in results], [("earth.pdf", 2)])

    def test_blank_question_or_zero_top_k_returns_nothing(self):
        self.assertEqual(engine.search(self.index, "   ", self.embedder), [])
        self.assertEqual(engine.search(self.index, "moon", self.embedder, top_k=0), [])

    def test_query_is_embedded_once(self):
        before = self.embedder.texts_embedded
        engine.search(self.index, "volcano", self.embedder)
        self.assertEqual(self.embedder.texts_embedded, before + 1)


# --------------------------------------------------------------------------
# Prompt
# --------------------------------------------------------------------------

class PromptTests(unittest.TestCase):
    def test_prompt_contains_numbered_sources_question_and_rules(self):
        results = [
            make_result("First passage text.", "a.pdf", 3),
            make_result("Second passage text.", "sub/b.pdf", 12),
        ]
        prompt = engine.build_prompt("  What is the goal?  ", results)

        self.assertIn("[Source 1: a.pdf, page 3]\nFirst passage text.", prompt)
        self.assertIn("[Source 2: sub/b.pdf, page 12]\nSecond passage text.", prompt)
        self.assertIn("USER QUESTION:\nWhat is the goal?\n", prompt)
        self.assertIn("same language as the user's question", prompt)
        self.assertIn("Use only the supplied document excerpts", prompt)
        self.assertIn("Never invent citations", prompt)
        self.assertLess(prompt.index("Source 1"), prompt.index("Source 2"))
        self.assertTrue(prompt.rstrip().endswith("ANSWER:"))

    def test_persian_and_portuguese_questions_are_kept_intact(self):
        results = [make_result("متن نمونه", "fa.pdf", 1)]
        for question in ("هدف اصلی این پژوهش چیست؟", "Qual é o objetivo principal da pesquisa?"):
            self.assertIn(question, engine.build_prompt(question, results))
        self.assertIn("متن نمونه", engine.build_prompt("q", results))

    def test_prompt_without_sources_is_rejected(self):
        with self.assertRaises(ValueError):
            engine.build_prompt("question", [])


# --------------------------------------------------------------------------
# Ollama (HTTP is always mocked)
# --------------------------------------------------------------------------

class OllamaTests(unittest.TestCase):
    def test_successful_call_returns_stripped_text_and_sends_expected_payload(self):
        with mock.patch.object(
            engine, "_http_post",
            return_value=FakeResponse(200, {"response": "  The answer. [Source 1]\n"}),
        ) as post:
            text = engine.call_ollama("my prompt")

        self.assertEqual(text, "The answer. [Source 1]")
        url, payload, timeout = post.call_args.args
        self.assertEqual(url, "http://localhost:11434/api/generate")
        self.assertEqual(payload["model"], "qwen2.5:3b")
        self.assertEqual(payload["prompt"], "my prompt")
        self.assertIs(payload["stream"], False)
        self.assertEqual(payload["options"]["temperature"], 0.1)
        self.assertEqual(payload["options"]["num_ctx"], 4096)
        self.assertEqual(timeout, (5, 300))

    def test_connection_failure_gives_helpful_error(self):
        with mock.patch.object(
            engine, "_http_post", side_effect=requests.ConnectionError("refused")
        ):
            with self.assertRaises(engine.OllamaError) as caught:
                engine.call_ollama("prompt")
        self.assertIn("running", str(caught.exception))

    def test_timeout_is_reported_as_ollama_error(self):
        with mock.patch.object(engine, "_http_post", side_effect=requests.Timeout("slow")):
            with self.assertRaises(engine.OllamaError):
                engine.call_ollama("prompt")

    def test_http_error_includes_ollama_message(self):
        response = FakeResponse(404, {"error": "model 'qwen2.5:3b' not found"})
        with mock.patch.object(engine, "_http_post", return_value=response):
            with self.assertRaises(engine.OllamaError) as caught:
                engine.call_ollama("prompt")
        self.assertIn("404", str(caught.exception))
        self.assertIn("not found", str(caught.exception))

    def test_invalid_or_empty_responses_are_errors(self):
        for response in (FakeResponse(200, None, "<html>"), FakeResponse(200, {"response": "  "}),
                         FakeResponse(200, ["unexpected"])):
            with mock.patch.object(engine, "_http_post", return_value=response):
                with self.assertRaises(engine.OllamaError):
                    engine.call_ollama("prompt")

    def test_non_local_url_is_refused_before_any_request(self):
        with mock.patch.object(engine, "_http_post") as post:
            for url in ("https://api.example.com/v1/generate", "http://192.168.1.20:11434/api/generate"):
                with self.assertRaises(ValueError):
                    engine.call_ollama("secret document text", url=url)
        post.assert_not_called()

    def test_loopback_addresses_are_accepted(self):
        for url in ("http://127.0.0.1:11434/api/generate", "http://[::1]:11434/api/generate"):
            with mock.patch.object(engine, "_http_post", return_value=FakeResponse(200, {"response": "ok"})):
                self.assertEqual(engine.call_ollama("p", url=url), "ok")


class AnswerQuestionTests(TempDirTestCase):
    def test_answer_combines_search_prompt_and_model_output(self):
        write_pdf(self.papers / "plants.pdf", [PLANTS])
        write_pdf(self.papers / "earth.pdf", [VOLCANO, OCEAN])
        embedder = FakeEmbedder()
        index = engine.build_index(self.papers, embedder, use_cache=False)

        with mock.patch.object(
            engine, "_http_post", return_value=FakeResponse(200, {"response": "Chlorophyll absorbs light. [Source 1]"})
        ) as post:
            answer = engine.answer_question("What does chlorophyll absorb?", index, embedder, top_k=2)

        self.assertEqual(answer.text, "Chlorophyll absorbs light. [Source 1]")
        self.assertEqual(len(answer.sources), 2)
        self.assertEqual(answer.sources[0].chunk.file, "plants.pdf")
        sent_prompt = post.call_args.args[1]["prompt"]
        self.assertIn("[Source 1: plants.pdf, page 1]", sent_prompt)
        self.assertIn("What does chlorophyll absorb?", sent_prompt)

    def test_no_relevant_passages_skips_the_model(self):
        with mock.patch.object(engine, "_http_post") as post:
            answer = engine.answer_question("anything", Index(), FakeEmbedder())
        post.assert_not_called()
        self.assertEqual(answer.sources, [])
        self.assertIn("No relevant passages", answer.text)


# --------------------------------------------------------------------------
# Isolation and local-only behaviour
# --------------------------------------------------------------------------

class IsolationTests(unittest.TestCase):
    def test_importing_engine_loads_no_gui_and_no_embedding_library(self):
        folder = str(Path(engine.__file__).resolve().parent)
        code = (
            "import sys; sys.path.insert(0, sys.argv[1]); "
            "import papernest_engine; "
            "bad = [m for m in ('PySide6', 'PyQt5', 'PyQt6', 'sentence_transformers', 'torch') "
            "if m in sys.modules]; "
            "print(','.join(bad))"
        )
        result = subprocess.run(
            [sys.executable, "-I", "-c", code, folder],
            capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "")

    def test_sentence_embedder_does_not_load_a_model_when_created(self):
        embedder = engine.SentenceEmbedder()
        self.assertIsNone(embedder._model)
        self.assertEqual(embedder.name, "paraphrase-multilingual-MiniLM-L12-v2")
        self.assertEqual(embedder([]).shape, (0, 0))

    def test_offline_option_sets_hugging_face_offline_variables(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("HF_HUB_OFFLINE", None)
            os.environ.pop("TRANSFORMERS_OFFLINE", None)
            engine.SentenceEmbedder(offline=True)
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
            self.assertEqual(os.environ["TRANSFORMERS_OFFLINE"], "1")

    def test_embedder_encodes_on_cpu_with_normalised_output(self):
        fake_model = mock.Mock()
        fake_model.encode.return_value = np.array([[3.0, 4.0]])
        embedder = engine.SentenceEmbedder()
        embedder._model = fake_model

        vectors = embedder(["hello"])

        self.assertEqual(vectors.dtype, np.float32)
        kwargs = fake_model.encode.call_args.kwargs
        self.assertTrue(kwargs["normalize_embeddings"])
        self.assertFalse(kwargs["show_progress_bar"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
