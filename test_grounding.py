"""Unit tests for papernest_grounding (pure functions; no model, no network, no files).

Run from the project folder with:

    C:\\Users\\Kamran\\anaconda3\\python.exe -m unittest test_grounding -v
"""

import unittest

import papernest_grounding as g
from papernest_grounding import EvidenceUnit


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------

EN_STAGES = (
    "The study followed four stages:\n"
    "1. Qualitative phase\n"
    "2. Instrument development\n"
    "3. Quantitative phase\n"
    "4. Integration and interpretation of findings\n"
    "Sampling was purposive."
)

FA_STAGES = (
    "این پژوهش در چهار مرحله انجام شد:\n"
    "۱. مرحله کیفی\n"
    "۲. توسعه ابزار\n"
    "۳. مرحله کمی\n"
    "۴. تلفیق و تفسیر یافته‌ها\n"
    "نمونه‌گیری هدفمند بود."
)


def units_from(text, source=1, window=0, first_id=1):
    return g.build_units(text, window, lambda offset: source, first_id=first_id)


def codes(problems):
    return {p.code for p in problems}


# --------------------------------------------------------------------------
# Normalisation, scripts, languages
# --------------------------------------------------------------------------

class NormalisationTests(unittest.TestCase):
    def test_persian_digits_zwnj_and_arabic_letters_are_normalised(self):
        self.assertEqual(g.tokenize("یافته‌ها ۱۲"), ["یافته", "ها", "12"])
        self.assertEqual(g.tokenize("كتاب علي"), g.tokenize("کتاب علی"))
        self.assertEqual(g.tokenize("٣ مرحله"), ["3", "مرحله"])

    def test_script_ratio(self):
        self.assertGreater(g.script_ratio("این پژوهش در چهار مرحله"), 0.95)
        self.assertEqual(g.script_ratio("The study followed four stages"), 0.0)
        self.assertEqual(g.script_ratio("12345 [Source 1]"), 0.0)

    def test_detect_language(self):
        self.assertEqual(g.detect_language("مراحل پژوهش کدامند؟"), "fa")
        self.assertEqual(g.detect_language("Quais são as etapas da pesquisa?"), "pt")
        self.assertEqual(g.detect_language("What are the stages of the study?"), "en")

    def test_messages_exist_in_all_three_languages_and_fall_back_to_english(self):
        for language in ("en", "pt", "fa"):
            self.assertTrue(g.message("insufficient", language))
            self.assertIn("4", g.message("count_mismatch", language, expected=4, found=3))
        self.assertEqual(g.message("insufficient", "xx"), g.message("insufficient", "en"))


# --------------------------------------------------------------------------
# Structure: list items, line unwrapping, merging, sentences
# --------------------------------------------------------------------------

class StructureTests(unittest.TestCase):
    def test_item_markers(self):
        cases = {
            "1. Qualitative phase": ("num", 1),
            "2) Instrument": ("num", 2),
            "۳. مرحله کمی": ("num", 3),
            "٤. تلفیق": ("num", 4),
            "• First point": ("bullet", None),
            "- dash point": ("bullet", None),
            "Stage 2: Instrument": ("word", 2),
            "Phase three": ("word", 3),
            "مرحله اول: کیفی": ("word", 1),
            "مرحله‌ی دوم": ("word", 2),
            "Etapa 4 – integração": ("word", 4),
            "First, we interviewed": ("word", 1),
            "Primeiro: entrevistas": ("word", 1),
        }
        for text, expected in cases.items():
            self.assertEqual(g.item_info(text), expected, text)

    def test_ordinary_text_is_not_a_list_item(self):
        for text in ("1.5 Methods", "In 2019 the study", "The first stage was", "3-4 weeks",
                     "Stage of the art"):
            self.assertEqual(g.item_info(text), (None, None), text)

    def test_normalize_structure_unwraps_lines_but_keeps_list_items(self):
        raw = (
            "The study followed four\nstages and was careful:\n"
            "1. Qualitative\nphase\n2. Instrument development\n"
            "3. Quantitative phase\n\nNext paragraph starts\nhere."
        )
        self.assertEqual(
            g.normalize_structure(raw).split("\n"),
            [
                "The study followed four stages and was careful:",
                "1. Qualitative phase",
                "2. Instrument development",
                "3. Quantitative phase",
                "Next paragraph starts here.",
            ],
        )

    def test_merge_overlapping_removes_shared_text_and_reports_offsets(self):
        first = "alpha beta gamma delta epsilon zeta"
        second = "delta epsilon zeta eta theta iota"
        merged, offsets = g.merge_overlapping([first, second])
        self.assertEqual(merged, "alpha beta gamma delta epsilon zeta eta theta iota")
        self.assertEqual(offsets, [0, first.index("delta")])

    def test_merge_without_overlap_uses_a_line_break(self):
        merged, offsets = g.merge_overlapping(["first page text here", "second page words"])
        self.assertEqual(merged, "first page text here\nsecond page words")
        self.assertEqual(offsets, [0, len("first page text here") + 1])

    def test_sentence_offsets_point_at_the_sentence_start(self):
        text = "First sentence here. Second one follows!\n1. Item one\n2. Item two."
        for offset, sentence in g.split_sentences_with_offsets(text):
            self.assertTrue(text[offset:].startswith(sentence), sentence)
        self.assertEqual(
            [s for _, s in g.split_sentences_with_offsets(text)],
            ["First sentence here.", "Second one follows!", "1. Item one", "2. Item two."],
        )

    def test_list_numbers_do_not_split_sentences(self):
        sentences = [s for _, s in g.split_sentences_with_offsets("1. Qualitative phase\n2. Instrument")]
        self.assertEqual(sentences, ["1. Qualitative phase", "2. Instrument"])

    def test_persian_question_mark_ends_a_sentence(self):
        sentences = [s for _, s in g.split_sentences_with_offsets("هدف چیست؟ هدف این است.")]
        self.assertEqual(sentences, ["هدف چیست؟", "هدف این است."])

    def test_build_units_numbers_units_and_looks_up_sources(self):
        offsets = [0, EN_STAGES.index("3. Quantitative")]
        units = g.build_units(EN_STAGES, 0, g.source_lookup(offsets, first_source=1))
        self.assertEqual([u.id for u in units], [1, 2, 3, 4, 5, 6])
        self.assertEqual([u.source for u in units], [1, 1, 1, 2, 2, 2])
        self.assertEqual([u.marker for u in units], [None, "num", "num", "num", "num", None])
        self.assertEqual([u.number for u in units][1:5], [1, 2, 3, 4])


# --------------------------------------------------------------------------
# Enumerations
# --------------------------------------------------------------------------

class EnumerationTests(unittest.TestCase):
    def setUp(self):
        self.en = units_from(EN_STAGES)
        self.fa = units_from(FA_STAGES)

    def test_find_runs_for_english_persian_and_bullets(self):
        for units in (self.en, self.fa):
            runs = g.find_runs(units)
            self.assertEqual(len(runs), 1)
            self.assertEqual([u.number for u in runs[0]], [1, 2, 3, 4])

        bullets = units_from("• one idea\n• another idea\n• third idea")
        self.assertEqual([len(r) for r in g.find_runs(bullets)], [3])

    def test_runs_break_on_number_gaps_and_do_not_cross_windows(self):
        broken = units_from("1. alpha\n2. beta\n4. delta")
        self.assertEqual([[u.number for u in r] for r in g.find_runs(broken)], [[1, 2]])

        first = units_from("1. alpha\n2. beta", window=0)
        second = units_from("3. gamma\n4. delta", window=1, first_id=3)
        self.assertEqual(len(g.find_runs(first + second)), 2)

    def test_detail_sentences_between_items_do_not_break_a_run(self):
        units = units_from("1. Qualitative phase\nWe interviewed experts.\n2. Instrument development\n3. Quantitative phase")
        self.assertEqual([u.number for u in g.find_runs(units)[0]], [1, 2, 3])

    def test_count_claims(self):
        self.assertEqual(g.count_claims("The study followed four stages"), [4])
        self.assertEqual(g.count_claims("O estudo teve quatro etapas"), [4])
        self.assertEqual(g.count_claims("این پژوهش در چهار مرحله انجام شد"), [4])
        self.assertEqual(g.count_claims("این پژوهش در ۳ مرحله انجام شد"), [3])
        self.assertEqual(g.count_claims("four main phases were used"), [4])
        self.assertEqual(g.count_claims("Stage 2: Instrument development"), [])
        self.assertEqual(g.count_claims("2. Stage two of the study"), [])
        self.assertEqual(g.count_claims("we studied 40 participants"), [])

    def test_asks_for_enumeration(self):
        for question in ("What are the stages of the study?", "Quais são as etapas?",
                         "مراحل پژوهش کدامند؟", "How many phases were there?",
                         "پژوهش در چند مرحله انجام شد؟", "List the steps"):
            self.assertTrue(g.asks_for_enumeration(question), question)
        for question in ("What is the goal of the study?", "هدف اصلی این پژوهش چیست؟",
                         "What happened in the third stage?"):
            self.assertFalse(g.asks_for_enumeration(question), question)

    def test_selecting_one_item_does_not_force_the_whole_list_by_default(self):
        item_two = self.en[2].id
        self.assertEqual(g.complete_selection([item_two], self.en), [item_two])

    def test_question_about_a_list_completes_it_with_its_introduction(self):
        item_two = self.en[2].id
        completed = g.complete_selection([item_two], self.en, force_lists=True)
        self.assertEqual(completed, [1, 2, 3, 4, 5])
        self.assertEqual(g.complete_selection([item_two], self.fa, force_lists=True), [1, 2, 3, 4, 5])

    def test_two_selected_items_complete_the_list(self):
        self.assertEqual(g.complete_selection([2, 5], self.en), [1, 2, 3, 4, 5])

    def test_selecting_only_the_introduction_brings_the_items(self):
        self.assertEqual(g.complete_selection([1], self.en), [1, 2, 3, 4, 5])

    def test_unknown_ids_are_ignored(self):
        self.assertEqual(g.complete_selection([99], self.en), [])

    def test_expected_item_count(self):
        self.assertEqual(g.expected_item_count(self.en), 4)
        self.assertEqual(g.expected_item_count(self.fa), 4)
        self.assertIsNone(g.expected_item_count(units_from("1. alpha\n2. beta")))
        self.assertIsNone(g.expected_item_count(units_from("There were three stages. Later four phases appeared.")))


# --------------------------------------------------------------------------
# Verbatim answer
# --------------------------------------------------------------------------

class ComposeTests(unittest.TestCase):
    def test_items_keep_their_lines_order_and_citations(self):
        units = units_from(EN_STAGES)[:5]
        text = g.compose_extractive(units)
        self.assertEqual(
            text.split("\n"),
            [
                "The study followed four stages: [Source 1]",
                "1. Qualitative phase [Source 1]",
                "2. Instrument development [Source 1]",
                "3. Quantitative phase [Source 1]",
                "4. Integration and interpretation of findings [Source 1]",
            ],
        )

    def test_units_are_ordered_by_document_position_not_by_selection_order(self):
        units = units_from(EN_STAGES)
        shuffled = [units[4], units[1], units[3], units[2]]
        lines = g.compose_extractive(shuffled).split("\n")
        self.assertEqual([line.split(" ")[0] for line in lines], ["1.", "2.", "3.", "4."])

    def test_sentences_from_one_source_share_one_citation_and_sources_change_paragraph(self):
        a = EvidenceUnit(1, 1, 0, 0, "First fact here.")
        b = EvidenceUnit(2, 1, 0, 1, "Second fact here.")
        c = EvidenceUnit(3, 2, 1, 0, "Third fact elsewhere.")
        self.assertEqual(
            g.compose_extractive([a, b, c]).split("\n"),
            ["First fact here. Second fact here. [Source 1]", "Third fact elsewhere. [Source 2]"],
        )

    def test_text_is_never_modified_literal_backslash_sequences_survive(self):
        unit = EvidenceUnit(1, 1, 0, 0, r"Files are stored in C:\new\folder and C:\temp.")
        self.assertIn(r"C:\new\folder and C:\temp.", g.compose_extractive([unit]))


# --------------------------------------------------------------------------
# Reading the model's selection
# --------------------------------------------------------------------------

class ParseSelectionTests(unittest.TestCase):
    valid = {1, 2, 3, 4, 5}

    def test_plain_json(self):
        self.assertEqual(g.parse_selection('{"ids": [3, 1, 3]}', self.valid), [3, 1])

    def test_invalid_ids_and_non_numbers_are_dropped(self):
        self.assertEqual(g.parse_selection('{"ids": [2, 99, "E4", "x", true, 2.5]}', self.valid), [2, 4])

    def test_empty_list_means_nothing_relevant(self):
        self.assertEqual(g.parse_selection('{"ids": []}', self.valid), [])

    def test_json_inside_other_text_is_found(self):
        self.assertEqual(g.parse_selection('Sure! {"ids": [2]} hope that helps', self.valid), [2])

    def test_bare_list_is_accepted(self):
        self.assertEqual(g.parse_selection("[1, 2]", self.valid), [1, 2])

    def test_unreadable_output_gives_none(self):
        for bad in ("", "no json here", '{"answer": "text"}', '{"ids": "1,2"}', "{broken"):
            self.assertIsNone(g.parse_selection(bad, self.valid), bad)


# --------------------------------------------------------------------------
# Splitting a draft into cited sentences
# --------------------------------------------------------------------------

class CitedSentenceTests(unittest.TestCase):
    def test_citation_before_or_after_the_full_stop(self):
        for text in ("The study was careful [Source 1].", "The study was careful. [Source 1]"):
            sentences = g.split_cited_sentences(text)
            self.assertEqual([(s.cites) for s in sentences], [(1,)], text)
            self.assertEqual(sentences[0].text.rstrip(".").strip(), "The study was careful")

    def test_several_citations_join_the_same_sentence(self):
        (sentence,) = g.split_cited_sentences("The study was careful. [Source 1][Source 2]")
        self.assertEqual(sentence.cites, (1, 2))

    def test_sentences_and_lines_without_citations_are_kept_uncited(self):
        sentences = g.split_cited_sentences("One fact [Source 1]. Another fact.\nThird line [Source 2]")
        self.assertEqual([s.cites for s in sentences], [(1,), (), (2,)])


# --------------------------------------------------------------------------
# Validation of a model-written draft
# --------------------------------------------------------------------------

class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.en = units_from(EN_STAGES)[:5]      # intro + four items, one source
        self.fa = units_from(FA_STAGES)[:5]

    GOOD_EN = (
        "The study followed four stages: [Source 1]\n"
        "1. Qualitative phase [Source 1]\n"
        "2. Instrument development [Source 1]\n"
        "3. Quantitative phase [Source 1]\n"
        "4. Integration and interpretation of findings [Source 1]"
    )
    GOOD_FA = (
        "این پژوهش در چهار مرحله انجام شد: [Source 1]\n"
        "۱. مرحله کیفی [Source 1]\n"
        "۲. توسعه ابزار [Source 1]\n"
        "۳. مرحله کمی [Source 1]\n"
        "۴. تلفیق و تفسیر یافته‌ها [Source 1]"
    )

    # --- passing drafts ---------------------------------------------------

    def test_faithful_english_and_persian_drafts_pass(self):
        self.assertEqual(g.validate_answer(self.GOOD_EN, self.en, "What are the stages?"), [])
        self.assertEqual(g.validate_answer(self.GOOD_FA, self.fa, "مراحل پژوهش کدامند؟"), [])

    def test_faithful_paraphrase_in_one_sentence_passes(self):
        draft = ("The research has four stages: a qualitative phase, instrument development, "
                 "a quantitative phase, and integration and interpretation of findings. [Source 1]")
        self.assertEqual(g.validate_answer(draft, self.en, "What are the stages?"), [])

    def test_persian_digits_in_the_draft_match_ascii_digits_in_the_evidence(self):
        self.assertEqual(g.validate_answer(self.GOOD_FA.replace("چهار", "۴"), self.fa), [])

    # --- unsupported claims -----------------------------------------------

    def test_invented_claim_about_scientific_integrity_is_rejected(self):
        draft = (self.GOOD_EN + "\nThe findings were then combined with scientific integrity principles. [Source 1]")
        self.assertIn("unsupported", codes(g.validate_answer(draft, self.en, "What are the stages?")))

    def test_invented_claim_in_persian_is_rejected(self):
        draft = self.GOOD_FA + "\nیافته‌ها سپس با اصول صداقت علمی ترکیب شدند. [Source 1]"
        self.assertIn("unsupported", codes(g.validate_answer(draft, self.fa, "مراحل پژوهش کدامند؟")))

    def test_invented_number_is_rejected(self):
        draft = "The study followed four stages with 120 participants. [Source 1]"
        problems = g.validate_answer(draft, self.en)
        self.assertIn("unsupported", codes(problems))
        self.assertTrue(any("120" in p.detail for p in problems))

    def test_invented_causal_or_negating_wording_is_rejected(self):
        for sentence in ("The qualitative phase caused the instrument development. [Source 1]",
                         "The study did not include a quantitative phase. [Source 1]",
                         "پژوهش بنابراین چهار مرحله داشت. [Source 1]"):
            units = self.fa if g.script_ratio(sentence) > 0.5 else self.en
            self.assertIn("unsupported", codes(g.validate_answer(sentence, units)), sentence)

    def test_cue_word_already_in_the_evidence_is_allowed(self):
        units = units_from("The method was not applied to children.")
        self.assertEqual(g.validate_answer("The method was not applied to children. [Source 1]", units), [])

    def test_a_sentence_is_checked_against_the_source_it_cites(self):
        a = EvidenceUnit(1, 1, 0, 0, "The qualitative phase used interviews with experts.")
        b = EvidenceUnit(2, 2, 1, 0, "The quantitative phase used a national survey of schools.")
        right = "The quantitative phase used a national survey. [Source 2]"
        wrong = "The quantitative phase used a national survey. [Source 1]"
        self.assertEqual(g.validate_answer(right, [a, b]), [])
        self.assertIn("unsupported", codes(g.validate_answer(wrong, [a, b])))

    # --- citations ---------------------------------------------------------

    def test_uncited_sentence_is_rejected(self):
        draft = self.GOOD_EN + "\nSampling was purposive."
        self.assertIn("uncited", codes(g.validate_answer(draft, self.en)))

    def test_citation_to_a_source_that_does_not_exist_is_rejected(self):
        draft = self.GOOD_EN.replace("1. Qualitative phase [Source 1]", "1. Qualitative phase [Source 7]")
        self.assertIn("bad_citation", codes(g.validate_answer(draft, self.en)))

    def test_malformed_citations_are_rejected(self):
        for bad in ("[Source 1, 2]", "[Sources 1-2]", "[E3]", "[Source]"):
            draft = f"The study followed four stages. {bad}"
            self.assertIn("malformed_citation", codes(g.validate_answer(draft, self.en)), bad)

    def test_citation_after_the_full_stop_is_accepted(self):
        draft = "The study followed four stages: 1. Qualitative phase. [Source 1]"
        self.assertNotIn("uncited", codes(g.validate_answer(draft, self.en)))

    def test_empty_draft_is_rejected(self):
        self.assertEqual(codes(g.validate_answer("  [Source 1] ", self.en)), {"empty"})

    # --- research stages -----------------------------------------------------

    def test_missing_stage_is_rejected(self):
        draft = ("The study followed four stages: [Source 1]\n1. Qualitative phase [Source 1]\n"
                 "2. Instrument development [Source 1]\n3. Quantitative phase [Source 1]")
        problems = g.validate_answer(draft, self.en, "What are the stages?")
        self.assertIn("missing_item", codes(problems))
        self.assertTrue(any("Integration" in p.detail for p in problems))

    def test_missing_stage_in_persian_is_rejected(self):
        draft = "\n".join(self.GOOD_FA.split("\n")[:4])
        self.assertIn("missing_item", codes(g.validate_answer(draft, self.fa, "مراحل پژوهش کدامند؟")))

    def test_stages_in_the_wrong_order_are_rejected(self):
        lines = self.GOOD_EN.split("\n")
        draft = "\n".join([lines[0], lines[1], lines[3], lines[2], lines[4]])
        self.assertIn("wrong_order", codes(g.validate_answer(draft, self.en)))

    def test_wrong_stage_count_is_rejected(self):
        draft = self.GOOD_EN.replace("four stages", "three stages")
        self.assertIn("count_mismatch", codes(g.validate_answer(draft, self.en)))
        draft_fa = self.GOOD_FA.replace("چهار", "پنج")
        self.assertIn("count_mismatch", codes(g.validate_answer(draft_fa, self.fa)))

    def test_correct_count_is_accepted(self):
        self.assertNotIn("count_mismatch", codes(g.validate_answer(self.GOOD_EN, self.en)))

    # --- repetition --------------------------------------------------------------

    def test_repeated_sentence_is_rejected_not_silently_deleted(self):
        draft = self.GOOD_EN + "\nThe study followed four stages: [Source 1]"
        self.assertIn("duplicate", codes(g.validate_answer(draft, self.en)))

    def test_near_duplicate_sentence_is_rejected(self):
        units = units_from("Teachers reported higher motivation after the programme ended in spring.")
        draft = ("Teachers reported higher motivation after the programme ended. [Source 1]\n"
                 "After the programme ended in spring, teachers reported higher motivation. [Source 1]")
        self.assertIn("duplicate", codes(g.validate_answer(draft, units)))

    def test_distinct_list_items_are_not_duplicates(self):
        self.assertNotIn("duplicate", codes(g.validate_answer(self.GOOD_EN, self.en)))

    # --- language ----------------------------------------------------------------

    def test_persian_question_requires_a_persian_answer(self):
        english_draft = ("The study followed four stages: qualitative phase, instrument development, "
                         "quantitative phase, and integration and interpretation of findings. [Source 1]")
        self.assertIn("wrong_language", codes(g.validate_answer(english_draft, self.en, "مراحل پژوهش کدامند؟")))
        self.assertNotIn("wrong_language", codes(g.validate_answer(self.GOOD_FA, self.fa, "مراحل پژوهش کدامند؟")))

    def test_latin_question_rejects_a_persian_answer(self):
        self.assertIn("wrong_language", codes(g.validate_answer(self.GOOD_FA, self.fa, "What are the stages?")))


class SynthesisValidationTests(unittest.TestCase):
    """Rules that decide whether a flowing summary is accepted."""

    DOC = (
        "پژوهش حاضر با رویکرد آمیخته اکتشافی متوالی و در چهار مرحله انجام شد:\n"
        "۱. مرحله کیفی\n۲. تدوین ابزار\n۳. مرحله کمی\n۴. تلفیق و تفسیر یافته‌ها\n"
        "در مرحله کیفی با استفاده از تحلیل مضمون ابعاد الگو شناسایی شد. "
        "در مرحله کمی داده‌ها با پرسشنامه ۸۰ گویه‌ای گردآوری و با SPSS و AMOS تحلیل شد.\n"
        "هفت مدل اندازه‌گیری با ۲۱ زیرمؤلفه بررسی شد:\n"
        + "\n".join(f"{n}. زیرمؤلفه شماره {n} مدل اندازه‌گیری" for n in range(1, 22))
    )
    SAME = staticmethod(lambda texts: [[1.0, 0.0] for _ in texts])
    DIFFERENT = staticmethod(lambda texts: [[1.0, 0.0]] + [[0.0, 1.0] for _ in texts[1:]])

    def units(self):
        return g.build_units(self.DOC, 0, lambda offset: 1)

    SUMMARY = (
        "پژوهش با رویکرد آمیخته اکتشافی متوالی در چهار مرحله انجام شد: مرحله کیفی، تدوین ابزار، "
        "مرحله کمی و تلفیق و تفسیر یافته‌ها. [Source 1] "
        "در مرحله کمی داده‌ها با پرسشنامه ۸۰ گویه‌ای گردآوری و با SPSS و AMOS تحلیل شد. [Source 1]"
    )

    def problems(self, draft, **kwargs):
        return [p.code for p in g.validate_answer(draft, self.units(), "روش اجرای پژوهش چیست؟", **kwargs)]

    def test_a_summary_may_leave_out_a_catalogue_it_does_not_talk_about(self):
        self.assertEqual(self.problems(self.SUMMARY), [])

    def test_a_list_the_summary_does_use_must_still_be_complete(self):
        draft = "پژوهش در چهار مرحله انجام شد: مرحله کیفی و مرحله کمی. [Source 1]"
        self.assertIn("missing_item", self.problems(draft))

    def test_a_question_asking_for_a_list_needs_a_list(self):
        units = self.units()
        found = g.validate_answer("پژوهش آمیخته بود. [Source 1]", units, "مراحل پژوهش را فهرست کن")
        self.assertIn("missing_item", [p.code for p in found])

    def test_ordinary_new_words_are_forgiven_only_when_the_meaning_matches(self):
        draft = "در بخش کیفی، تحلیل مضمون به کار رفته و ابعاد الگو مشخص گردیده است. [Source 1]"
        self.assertIn("unsupported", self.problems(draft))
        self.assertEqual(self.problems(draft, embed=self.SAME), [])
        self.assertIn("unsupported", self.problems(draft, embed=self.DIFFERENT))

    def test_a_changed_number_is_never_forgiven_by_similarity(self):
        draft = "در مرحله کمی داده‌ها با پرسشنامه ۹۰ گویه‌ای گردآوری شد. [Source 1]"
        self.assertIn("unsupported", self.problems(draft, embed=self.SAME))

    def test_an_invented_tool_name_is_never_forgiven_by_similarity(self):
        draft = "در مرحله کمی داده‌ها با نرم‌افزار Stata تحلیل شد. [Source 1]"
        self.assertIn("unsupported", self.problems(draft, embed=self.SAME))

    def test_new_negation_is_never_forgiven_by_similarity(self):
        draft = "در مرحله کمی داده‌ها تحلیل نشد. [Source 1]"
        self.assertIn("unsupported", self.problems(draft, embed=self.SAME))

    def test_stages_listed_out_of_order_in_one_sentence_are_rejected(self):
        draft = ("پژوهش در چهار مرحله انجام شد: تدوین ابزار، مرحله کیفی، مرحله کمی و تلفیق و تفسیر یافته‌ها. "
                 "[Source 1]")
        self.assertIn("wrong_order", self.problems(draft))

    def test_a_narrative_sentence_that_mentions_a_few_stages_is_not_an_ordering_error(self):
        draft = self.SUMMARY + " در پایان یافته‌های کیفی و کمی تلفیق و تفسیر شدند. [Source 1]"
        self.assertEqual(self.problems(draft), [])

    def test_a_long_list_is_not_completed_unless_the_question_asks_for_it(self):
        units = self.units()
        picked = [u.id for u in units if "زیرمؤلفه شماره ۳" in u.text or "زیرمؤلفه شماره ۴" in u.text or "زیرمؤلفه شماره 3" in u.text or "زیرمؤلفه شماره 4" in u.text]
        self.assertEqual(len(picked), 2)
        self.assertEqual(g.complete_selection(picked, units), sorted(picked))
        self.assertGreater(len(g.complete_selection(picked, units, force_lists=True)), 20)

    def test_salvage_keeps_only_supported_sentences_and_never_a_draft_that_lost_a_stage(self):
        units = self.units()
        draft = self.SUMMARY + " این روش به کاهش هزینه‌ها منجر نشد. [Source 1]"
        kept = g.salvage_draft(draft, units, "روش اجرای پژوهش چیست؟")
        self.assertIsNotNone(kept)
        self.assertNotIn("هزینه", kept)
        self.assertIn("SPSS", kept)
        lost = "پژوهش در چهار مرحله انجام شد: مرحله کیفی و مرحله کمی. [Source 1]"
        self.assertIsNone(g.salvage_draft(lost, units, "روش اجرای پژوهش چیست؟"))


class BudgetTests(unittest.TestCase):
    def setUp(self):
        text = "\n".join(["Sentence about the topic number %d is here today." % n for n in range(10)])
        self.units = g.build_units(text, 0, lambda o: 1)
        self.scores = {u.id: (1.0 if u.id in (2, 3) else 0.1) for u in self.units}

    def test_everything_is_kept_when_it_fits(self):
        ids = [u.id for u in self.units]
        self.assertEqual(g.fit_budget(self.units, ids, self.scores, 10_000), ids)

    def test_the_best_matches_are_kept_in_document_order_and_weak_ones_are_not_added_as_filler(self):
        ids = [u.id for u in self.units]
        kept = g.fit_budget(self.units, ids, self.scores, 400)
        self.assertEqual(kept, [2, 3])

    def test_the_single_best_match_is_kept_even_if_it_exceeds_the_budget(self):
        ids = [u.id for u in self.units]
        self.assertEqual(g.fit_budget(self.units, ids, self.scores, 5), [2])

    def test_protected_evidence_is_kept_even_when_it_scores_low_and_the_budget_is_tight(self):
        ids = [u.id for u in self.units]
        kept = g.fit_budget(self.units, ids, self.scores, 400, protect=[7])
        self.assertEqual(kept, [2, 3, 7])
        self.assertEqual(g.fit_budget(self.units, ids, self.scores, 400), [2, 3], "without protection it is dropped")


class MainStudyUnitTests(unittest.TestCase):
    SEQUENTIAL = "این پژوهش با رویکرد اکتشافی متوالی انجام شد، در گام اول با بررسی ادبیات موضوعی مدل استخراج گردید."

    def units(self, *sentences):
        return g.build_units("\n".join(sentences), 0, lambda offset: 1)

    def test_only_a_sentence_that_names_the_present_study_and_its_design_counts(self):
        units = self.units(
            self.SEQUENTIAL,
            "روش تحقیق پیمایشی بود و داده‌ها با پرسشنامه و مصاحبه گردآوری شد.",   # no mention of this study
            "در پژوهش احمدی (۱۳۹۰) رویکرد کیفی و روش مصاحبه به کار رفت.",         # someone else's study
            "جامعه آماری پژوهش حاضر دانشجویان بودند.",                              # no design wording
        )
        self.assertEqual(g.main_study_method_units(units, "روش اجرای پژوهش چیست؟"), [1])

    def test_other_questions_have_no_required_units(self):
        units = self.units(self.SEQUENTIAL)
        self.assertEqual(g.main_study_method_units(units, "نتایج پژوهش چیست؟"), [])

    def test_a_draft_that_leaves_out_a_required_sentence_is_flagged(self):
        units = self.units(self.SEQUENTIAL)
        question = "روش اجرای پژوهش چیست؟"
        covering = "پژوهش با رویکرد اکتشافی متوالی و بررسی ادبیات موضوعی انجام شد. [Source 1]"
        other = "ابزار گردآوری اطلاعات پرسشنامه و روش میدانی است. [Source 1]"
        self.assertNotIn("missing_evidence", codes(g.validate_answer(covering, units, question, required_ids=[1])))
        self.assertIn("missing_evidence", codes(g.validate_answer(other, units, question, required_ids=[1])))
        self.assertNotIn("missing_evidence", codes(g.validate_answer(other, units, question)))


class ResultsQuestionHelperTests(unittest.TestCase):
    def test_questions_about_what_the_research_found(self):
        for q in ("نتیجهٔ نهایی پژوهش چه بوده است؟", "نتایج چه بود؟", "یافته‌های اصلی کدام‌اند؟",
                  "What were the results?", "What did the study conclude?", "Quais foram os resultados?"):
            self.assertTrue(g.asks_for_results(q) or "conclude" in q, q)
        for q in ("روش اجرای پژوهش چیست؟", "جامعه آماری چیست؟", "How was the sample selected?"):
            self.assertFalse(g.asks_for_results(q), q)

    def test_a_sentence_that_says_no_result_is_reported_is_recognised(self):
        for text in ("از آنجا که این سند یک نمونه آموزشی است، هیچ مصاحبه واقعی، نمونه آماری، نمره یا نتیجه تجربی در آن گزارش نمی‌شود.",
                     "ادعاهای آن درباره روش پیشنهادی‌اند و نتایج واقعی پژوهش نیستند.",
                     "این گزاره‌ها فرض‌های طراحی‌اند و نتایج تجربی محسوب نمی‌شوند.",
                     "No empirical results are reported in this document.",
                     "O documento não relata nenhum resultado."):
            self.assertTrue(g.states_no_results(text), text)
        for text in ("یافته‌ها نشان داد که ۷۲ درصد موافق بودند.", "روش پژوهش آمیخته است.",
                     "نتایج کیفی توضیح می‌دهند که چرا بعضی خطاها مهم‌اند."):
            self.assertFalse(g.states_no_results(text), text)

    def test_only_past_tense_findings_count_as_a_reported_result(self):
        for text in ("یافته‌ها نشان داد که ۷۲ درصد موافق بودند.", "نتایج به دست آمد: میانگین ۳٫۴ بود.",
                     "The survey showed that most students agreed.", "A pesquisa mostrou que a maioria concordou."):
            self.assertTrue(g.reports_findings(text), text)
        for text in ("از آنجا که متن حاضر برای آزمون نرم‌افزار ساخته شده است، ادعاهای آن درباره روش پیشنهادی‌اند و نتایج واقعی پژوهش نیستند.",
                     "نتایج کیفی توضیح می‌دهند که چرا بعضی خطاها برای کاربران مهم‌اند.",
                     "برای نمونه، سؤال «روش اجرای پژوهش چیست؟» باید به رویکرد آمیخته اکتشافی متوالی اشاره کند.",
                     "The results will show how users respond."):
            self.assertFalse(g.reports_findings(text), text)


def fa_units(text):
    return g.build_units(text, 0, lambda offset: 1)


class CitationRepairTests(unittest.TestCase):
    def setUp(self):
        self.units = [
            EvidenceUnit(1, 1, 0, 0, "پژوهش حاضر از نظر روش توصیفی از نوع پیمایشی است."),
            EvidenceUnit(2, 2, 0, 1, "ابزار گردآوری داده‌ها پرسشنامه محقق‌ساخته بود."),
            EvidenceUnit(3, 3, 0, 2, "جامعه آماری شامل اعضای هیئت علمی دانشگاه بود."),
        ]

    def test_a_missing_citation_is_added_for_the_one_source_that_supports_the_sentence(self):
        text, notes = g.repair_citations("ابزار گردآوری داده‌ها پرسشنامه محقق‌ساخته بود.", self.units)
        self.assertEqual(text, "ابزار گردآوری داده‌ها پرسشنامه محقق‌ساخته بود. [Source 2]")
        self.assertEqual(notes[0]["added"], [2])

    def test_each_sentence_gets_its_own_source(self):
        draft = "پژوهش حاضر از نظر روش توصیفی از نوع پیمایشی است. جامعه آماری شامل اعضای هیئت علمی دانشگاه بود."
        text, _ = g.repair_citations(draft, self.units)
        cites = [s.cites for s in g.split_cited_sentences(text)]
        self.assertEqual(cites, [(1,), (3,)])
        self.assertEqual(g.validate_answer(text, self.units, "روش پژوهش چیست؟"), [])

    def test_existing_citations_are_never_changed_even_if_wrong(self):
        draft = "ابزار گردآوری داده‌ها پرسشنامه محقق‌ساخته بود. [Source 1]"
        text, notes = g.repair_citations(draft, self.units)
        self.assertEqual(text, draft)
        self.assertEqual(notes, [])
        self.assertIn("unsupported", [p.code for p in g.validate_answer(text, self.units)])

    def test_an_unsupported_sentence_gets_no_citation(self):
        text, notes = g.repair_citations("آزمون تجزیه واریانس یکطرفه برای تحلیل استفاده شد.", self.units)
        self.assertNotIn("[Source", text)
        self.assertEqual(notes[0]["added"], [])

    def test_a_sentence_supported_by_too_many_sources_is_left_uncited(self):
        same = [EvidenceUnit(n, n, 0, n, "ابزار گردآوری داده‌ها پرسشنامه محقق‌ساخته بود.") for n in range(1, 6)]
        text, notes = g.repair_citations("ابزار گردآوری داده‌ها پرسشنامه محقق‌ساخته بود.", same)
        self.assertNotIn("[Source", text)
        self.assertEqual(len(notes[0]["supporters"]), 5)

    def test_a_few_supporting_sources_are_all_cited(self):
        two = [EvidenceUnit(1, 1, 0, 0, "ابزار گردآوری داده‌ها پرسشنامه محقق‌ساخته بود."),
               EvidenceUnit(2, 2, 0, 1, "ابزار گردآوری داده‌ها پرسشنامه محقق‌ساخته بود.")]
        text, _ = g.repair_citations("ابزار گردآوری داده‌ها پرسشنامه محقق‌ساخته بود.", two)
        self.assertTrue(text.endswith("[Source 1][Source 2]"))

    def test_very_short_text_is_never_given_a_citation(self):
        text, _ = g.repair_citations("بله.", self.units)
        self.assertNotIn("[Source", text)

    def test_line_structure_is_kept(self):
        draft = "ابزار گردآوری داده‌ها پرسشنامه محقق‌ساخته بود.\nجامعه آماری شامل اعضای هیئت علمی دانشگاه بود."
        text, _ = g.repair_citations(draft, self.units)
        self.assertEqual(len(text.split("\n")), 2)


class FragmentAndScopeTests(unittest.TestCase):
    def test_a_long_line_cut_by_the_layout_is_joined_with_its_continuation(self):
        text = "پژوهش حاضر از نظر هدف کاربردی و از نظر روش توصیفی از نوع پیمایشی است و جامعه آماری\nشامل تمامی اعضای هیئت علمی بود."
        units = fa_units(text)
        self.assertEqual(len(units), 1)
        self.assertTrue(units[0].complete)

    def test_a_short_heading_is_not_glued_to_the_next_sentence(self):
        units = fa_units("روش پژوهش\nپژوهش حاضر از نوع پیمایشی است.")
        self.assertEqual(len(units), 2)
        self.assertFalse(units[0].complete)
        self.assertTrue(units[1].complete)

    def test_a_cut_off_end_and_a_continuation_start_are_fragments(self):
        units = fa_units("نتایج تحلیل نشان داد که میانگین نمرات در گروه آزمایش به طور معناداری بیشتر از")
        self.assertFalse(units[0].complete)
        self.assertFalse(fa_units("، و همچنین نمونه انتخاب شد.")[0].complete)
        self.assertFalse(fa_units("and then the sample was chosen.")[0].complete)

    def test_list_items_are_complete_without_punctuation(self):
        self.assertTrue(all(u.complete for u in fa_units("۱. طراحی پرسشنامه\n۲. گردآوری داده‌ها")))

    def test_attribution(self):
        self.assertEqual(g.attribution("احمدی (۱۳۹۰) روش تجربی را به کار برد."), "other")
        self.assertEqual(g.attribution("Smith et al. used a survey."), "other")
        self.assertEqual(g.attribution("در پژوهش حاضر از پرسشنامه استفاده شد."), "current")
        self.assertEqual(g.attribution("Neste estudo, usamos um questionário."), "current")
        self.assertEqual(g.attribution("ارزیابی درونی موجب بهبود کیفیت می‌شود."), "neutral")

    def test_question_scope(self):
        self.assertTrue(g.question_scope("روش اجرای پژوهش چیست؟").asks_method)
        self.assertTrue(g.question_scope("What is the research methodology?").asks_method)
        self.assertTrue(g.question_scope("Qual é a metodologia do estudo?").asks_method)
        prior = g.question_scope("پژوهش‌های پیشین از چه روشی استفاده کردند؟")
        self.assertTrue(prior.asks_prior)
        self.assertFalse(prior.asks_method)
        self.assertTrue(g.question_scope("What did Smith (2010) find?").asks_prior)

    def test_screening_removes_fragments_other_studies_and_general_text_for_a_method_question(self):
        text = (
            "ارزیابی درونی موجب بهبود کیفیت آموزش می‌شود.\n"
            "احمدی (۱۳۹۰) با روش تجربی و آزمایشگاهی پژوهش کرد.\n"
            "پژوهش حاضر از نظر روش توصیفی از نوع پیمایشی است.\n"
            "نتایج تحلیل نشان داد که میانگین نمرات در گروه آزمایش به طور معناداری بیشتر از"
        )
        units = fa_units(text)
        kept, removed = g.screen_for_question(units, [u.id for u in units], "روش اجرای پژوهش چیست؟")
        self.assertEqual(kept, [3])
        self.assertEqual(set(removed.values()), {"other study", "general", "fragment"})

    def test_a_sentence_that_continues_a_prior_study_summary_is_treated_as_that_study(self):
        units = fa_units("احمدی (۱۳۹۰) مطالعه‌ای انجام داد.\nروش پژوهش او توصیفی و ابزار آن پرسشنامه بود.\n"
                         "در پژوهش حاضر از روش پیمایشی و پرسشنامه استفاده شد.")
        context = g.contextual_attribution(units)
        self.assertEqual([context[u.id] for u in units], ["other", "other", "current"])
        kept, removed = g.screen_for_question(units, [1, 2, 3], "روش اجرای پژوهش چیست؟")
        self.assertEqual(kept, [3])
        self.assertEqual(removed, {1: "other study", 2: "other study"})

    def test_screening_adds_the_current_study_method_sentence_the_model_missed(self):
        units = fa_units("ارزیابی درونی موجب بهبود کیفیت آموزش می‌شود.\nپژوهش حاضر از نظر روش توصیفی از نوع پیمایشی است.")
        kept, _ = g.screen_for_question(units, [1], "روش پژوهش چیست؟")
        self.assertEqual(kept, [2])

    def test_a_list_follows_its_introducing_sentence(self):
        units = fa_units("هفت مدل اندازه‌گیری بررسی شد:\n۱. مدل نخست\n۲. مدل دوم")
        kept, removed = g.screen_for_question(units, [1, 2, 3], "روش اجرای پژوهش چیست؟")
        self.assertEqual(kept, [])
        self.assertEqual(set(removed), {1, 2, 3})


def _units(*texts):
    return [EvidenceUnit(i + 1, 1, 0, i, t) for i, t in enumerate(texts)]


class ContradictionTests(unittest.TestCase):
    """Regression tests: drafts that reuse the source's words but change its meaning."""

    def assert_rejected(self, evidence, draft):
        problems = g.validate_answer(f"{draft} [Source 1]", _units(evidence))
        self.assertIn("unsupported", [p.code for p in problems], draft)

    def assert_accepted(self, evidence, draft):
        self.assertEqual(g.validate_answer(f"{draft} [Source 1]", _units(evidence)), [], draft)

    def test_dropped_negation(self):
        self.assert_rejected("The proposed controller is not stable under high gas flow conditions.",
                             "The proposed controller is stable under high gas flow conditions.")

    def test_dropped_contracted_negation(self):
        self.assert_rejected("The proposed controller isn't stable under high gas flow conditions.",
                             "The proposed controller is stable under high gas flow conditions.")

    def test_dropped_negation_portuguese(self):
        self.assert_rejected("O controlador proposto não permanece estável com alta vazão de gás.",
                             "O controlador proposto permanece estável com alta vazão de gás.")

    def test_dropped_negation_persian(self):
        self.assert_rejected("رابطه بین آموزش و عملکرد دانشجویان معنادار نیست.",
                             "رابطه بین آموزش و عملکرد دانشجویان معنادار است.")

    def test_negation_kept(self):
        s = "The proposed controller is not stable under high gas flow conditions."
        self.assert_accepted(s, s)

    def test_negation_in_another_sentence_does_not_leak(self):
        self.assert_accepted("The survey used 40 questions. The pilot was not published.",
                             "The survey used 40 questions.")

    def test_numbers_swapped(self):
        self.assert_rejected("Accuracy was 72 percent for model Alpha and 91 percent for model Beta.",
                             "Accuracy was 91 percent for model Alpha and 72 percent for model Beta.")

    def test_names_swapped_around_numbers(self):
        self.assert_rejected("Accuracy was 72 percent for model Alpha and 91 percent for model Beta.",
                             "Accuracy was 72 percent for model Beta and 91 percent for model Alpha.")

    def test_decimals_swapped(self):
        self.assert_rejected("The error fell to 2.5 percent after 5.2 hours of training.",
                             "The error fell to 5.2 percent after 2.5 hours of training.")

    def test_decimal_is_one_number(self):
        self.assert_rejected("The error was 2.5 percent in the final training run.",
                             "The error was 5.2 percent in the final training run.")

    def test_persian_decimal_matches_ascii(self):
        self.assertIsNone(g.unsupported_reason("خطای مدل ۲٫۵ درصد بود.", "خطای مدل 2.5 درصد بود."))

    def test_numbers_in_original_order(self):
        s = "Accuracy was 72 percent for model Alpha and 91 percent for model Beta."
        self.assert_accepted(s, s)

    def test_increase_to_decrease(self):
        self.assert_rejected("Treatment increased mortality among elderly patients in the cohort.",
                             "Treatment decreased mortality among elderly patients in the cohort.")

    def test_higher_to_lower(self):
        self.assert_rejected("Scores were higher in the experimental group after the course.",
                             "Scores were lower in the experimental group after the course.")

    def test_increase_to_decrease_persian(self):
        self.assert_rejected("آموزش باعث افزایش عملکرد دانشجویان گروه آزمایش شد.",
                             "آموزش باعث کاهش عملکرد دانشجویان گروه آزمایش شد.")

    def test_increase_to_decrease_portuguese(self):
        self.assert_rejected("O tratamento aumentou a mortalidade entre os pacientes idosos.",
                             "O tratamento diminuiu a mortalidade entre os pacientes idosos.")

    def test_same_direction_other_inflection(self):
        self.assert_accepted("Treatment increased mortality among elderly patients in the cohort.",
                             "Treatment increased the mortality among elderly patients in the cohort.")


class AttributionRegressionTests(unittest.TestCase):
    """Dates and numeric references must not turn the paper's own sentences into prior work."""

    def test_own_work(self):
        for text in (
            "We trained the model on 12000 images (March 2024).",
            "We used the Adam optimizer [12] with a learning rate of 0.001.",
            "The model was optimized with Adam [12].",
            "Data were collected from 120 students (2023).",
            "The survey ran in two waves (Spring 2022).",
            "داده‌ها از ۱۲۰ دانشجو گردآوری شد (مهر ۱۴۰۲).",
        ):
            self.assertNotEqual(g.attribution(text), "other", text)

    def test_other_work(self):
        for text in (
            "Smith (2010) used a randomized experiment.",
            "A randomized experiment was used (Smith, 2010).",
            "A randomized experiment was used (Smith and Jones 2010).",
            "Lee et al. trained a similar network.",
            "In [12], a convolutional network was trained.",
            "[12] proposed a convolutional network.",
            "Zhang [7] showed that dropout helps.",
            "احمدی (۱۳۹۰) روش تجربی را به کار برد.",
            "روش تجربی به کار رفت (خاتمی، ۱۳۹۲).",
        ):
            self.assertEqual(g.attribution(text), "other", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
