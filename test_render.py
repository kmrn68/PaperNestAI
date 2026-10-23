"""Tests for papernest_render: optional sources, settings and file-name display.

Run with:  C:\\Users\\Kamran\\anaconda3\\python.exe -m unittest test_engine test_grounding test_render -v
No window, model or network is used.
"""

import json
import re
import tempfile
import unicodedata
import unittest
from pathlib import Path
from unittest import mock

from docx import Document as WordDocument

import papernest_engine as engine
import papernest_grounding as grounding
import papernest_render as render
from papernest_engine import Answer, Chunk, SearchResult
from test_engine import FakeEmbedder, TempDirTestCase


def make_answer(file="paper.docx", text_marker=" [Source 1]"):
    chunk = Chunk("The study followed four stages: qualitative research and integration.", file, 0, 2)
    result = SearchResult(chunk, 0.8123)
    return Answer(
        "The study followed four stages." + text_marker,
        [result],
        mode="synthesized",
    )


class SourcesAreOptionalTests(unittest.TestCase):
    def setUp(self):
        self.answer = make_answer()

    def test_sources_are_hidden_by_default(self):
        self.assertFalse(render.load_show_sources(Path(tempfile.gettempdir()) / "papernest-no-such-file.json"))
        page = render.message_html("assistant", self.answer.text, self.answer)
        self.assertIn("The study followed four stages.", page)
        for hidden in ("[Source", "Sources used", "similarity", "0.812", "paper.docx", "qualitative research"):
            self.assertNotIn(hidden, page)

    def test_enabling_sources_shows_valid_citations_and_source_details(self):
        page = render.message_html("assistant", self.answer.text, self.answer, show_sources=True)
        self.assertIn("four stages. [Source 1]", page)
        self.assertIn("Sources used", page)
        self.assertIn("paper.docx", page)
        self.assertIn("Word passage 3 · page number unavailable", page)
        self.assertIn("similarity 0.812", page)
        self.assertIn("qualitative research", page)

    def test_pdf_sources_show_the_pdf_page(self):
        chunk = Chunk("Result text.", "report.pdf", 7, 0)
        answer = Answer("It works. [Source 1]", [SearchResult(chunk, 0.5)])
        page = render.message_html("assistant", answer.text, answer, show_sources=True)
        self.assertIn("PDF page 7 · passage 1", page)

    def test_every_citation_shown_maps_to_a_listed_source(self):
        answer = Answer("A. [Source 1] B. [Source 2]", [
            SearchResult(Chunk("first passage", "a.pdf", 1, 0), 0.7),
            SearchResult(Chunk("second passage", "b.pdf", 4, 1), 0.6),
        ])
        page = render.message_html("assistant", answer.text, answer, True)
        for number in grounding.cited_numbers(answer.text):
            self.assertRegex(page, rf"\[Source {number}\] <span dir=\"auto\">")
        views = render.source_views(answer)
        self.assertEqual([v.number for v in views], [1, 2])
        self.assertEqual([v.excerpt for v in views], ["first passage", "second passage"])

    def test_toggling_only_redraws_stored_answers(self):
        transcript = render.Transcript()
        transcript.add("user", "What are the stages?")
        transcript.add("assistant", self.answer.text, self.answer)
        with mock.patch.object(engine, "call_ollama") as llm, \
                mock.patch.object(engine, "build_index") as indexing, \
                mock.patch.object(engine, "answer_question") as asking:
            hidden = transcript.html(False)
            shown = transcript.html(True)
            hidden_again = transcript.html(False)
        llm.assert_not_called()
        indexing.assert_not_called()
        asking.assert_not_called()
        self.assertNotIn("Sources used", hidden)
        self.assertIn("Sources used", shown)
        self.assertEqual(hidden, hidden_again)
        self.assertIn("What are the stages?", hidden)

    def test_source_metadata_is_kept_internally_when_hidden(self):
        render.message_html("assistant", self.answer.text, self.answer, show_sources=False)
        self.assertEqual(len(self.answer.sources), 1)
        self.assertIn("[Source 1]", self.answer.text)
        self.assertEqual(self.answer.sources[0].chunk.file, "paper.docx")

    def test_answer_text_is_html_escaped(self):
        answer = Answer("a <b>bold</b> & claim [Source 1]", [SearchResult(Chunk("<script>x</script>", "a.docx", 0, 0), 0.1)])
        for flag in (False, True):
            page = render.message_html("assistant", answer.text, answer, flag)
            self.assertNotIn("<script>", page)
            self.assertNotIn("<b>bold", page)

    def test_persian_answers_are_right_to_left_in_both_modes(self):
        answer = Answer("پژوهش در چهار مرحله انجام شد. [Source 1]", [SearchResult(Chunk("متن فارسی", "فایل.docx", 0, 0), 0.5)])
        for flag in (False, True):
            self.assertIn('dir="rtl"', render.message_html("assistant", answer.text, answer, flag))
        self.assertNotIn("[Source", render.message_html("assistant", answer.text, answer, False))

    def test_unsupported_answers_look_the_same_in_both_modes(self):
        answer = Answer(grounding.message("insufficient", "en"), [], supported=False)
        self.assertEqual(
            render.message_html("assistant", answer.text, answer, False),
            render.message_html("assistant", answer.text, answer, True),
        )


class SettingsTests(TempDirTestCase):
    def test_the_choice_is_saved_and_restored(self):
        path = self.root / "settings.json"
        self.assertFalse(render.load_show_sources(path))
        self.assertTrue(render.save_show_sources(True, path))
        self.assertTrue(render.load_show_sources(path))
        self.assertTrue(render.save_show_sources(False, path))
        self.assertFalse(render.load_show_sources(path))

    def test_other_settings_survive_and_a_damaged_file_means_defaults(self):
        path = self.root / "settings.json"
        path.write_text(json.dumps({"other": 1}), encoding="utf-8")
        render.save_show_sources(True, path)
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"other": 1, "show_sources": True})
        path.write_text("{ not json", encoding="utf-8")
        self.assertFalse(render.load_show_sources(path))
        path.write_text('["list"]', encoding="utf-8")
        self.assertFalse(render.load_show_sources(path))

    def test_only_a_real_true_enables_sources(self):
        path = self.root / "settings.json"
        path.write_text('{"show_sources": "yes"}', encoding="utf-8")
        self.assertFalse(render.load_show_sources(path))

    def test_an_unwritable_location_does_not_crash(self):
        blocker = self.root / "file"
        blocker.write_text("x", encoding="utf-8")
        self.assertFalse(render.save_show_sources(True, blocker / "settings.json"))


class FileNameTests(TempDirTestCase):
    NAME = "نسخه اصلاح شده داوران گرامی.docx"

    def test_a_persian_name_with_spaces_is_kept_exactly_in_the_index(self):
        document = WordDocument()
        document.add_paragraph("متن آزمایشی برای نمایه‌سازی پژوهش.")
        document.save(str(self.papers / self.NAME))
        index = engine.build_index(self.papers, FakeEmbedder(), use_cache=False)
        self.assertFalse(index.errors)
        self.assertEqual({c.file for c in index.chunks}, {self.NAME})

    def test_names_survive_the_cache_unchanged(self):
        document = WordDocument()
        document.add_paragraph("متن آزمایشی برای نمایه‌سازی پژوهش.")
        document.save(str(self.papers / self.NAME))
        cache = self.root / "cache"
        engine.build_index(self.papers, FakeEmbedder(), cache_dir=cache)
        again = engine.build_index(self.papers, FakeEmbedder(), cache_dir=cache)
        self.assertEqual(again.cache_hits, 1)
        self.assertEqual({c.file for c in again.chunks}, {self.NAME})

    def test_display_name_removes_invisible_direction_marks_but_not_the_original(self):
        wrapped = "\u202b" + self.NAME + "\u202c"
        self.assertEqual(grounding.display_name(wrapped), self.NAME)
        self.assertEqual(wrapped, "\u202b" + self.NAME + "\u202c")   # strings are immutable: the stored name is untouched

    def test_display_name_keeps_persian_spelling_and_normalises_unicode(self):
        name = "گزارش\u200cنهایی.pdf"
        self.assertEqual(grounding.display_name(name), name, "the zero-width non-joiner is part of Persian spelling")
        decomposed = unicodedata.normalize("NFD", "relatório final.pdf")
        self.assertEqual(grounding.display_name(decomposed), unicodedata.normalize("NFC", decomposed))

    def test_a_name_that_is_already_damaged_is_not_guessed_at(self):
        damaged = "\ufffd\ufffdنسخه\ufffd.docx"
        self.assertEqual(grounding.display_name(damaged), damaged)

    def test_source_cards_show_the_cleaned_name_and_keep_the_stored_one(self):
        wrapped = "\u202b" + self.NAME + "\u202c"
        answer = Answer("پاسخ. [Source 1]", [SearchResult(Chunk("متن", wrapped, 0, 0), 0.4)])
        page = render.message_html("assistant", answer.text, answer, True)
        self.assertIn(self.NAME, page)
        self.assertNotIn("\u202b", page)
        self.assertEqual(answer.sources[0].chunk.file, wrapped)


if __name__ == "__main__":
    unittest.main(verbosity=2)
