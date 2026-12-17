# Changelog

## Unreleased

### Fixed
- Answer validation rejects a draft that drops a negation present in its source sentence (English, Portuguese, Persian).
- Answer validation rejects reversed direction words from a fixed list (increased/decreased, higher/lower, and Portuguese and Persian equivalents).
- Answer validation rejects numbers that are swapped between items, and compares decimals as whole numbers (2.5 is no longer equal to 5.2).
- Sentences containing a date in parentheses, such as "(March 2024)", or a numeric reference used for a method, such as "Adam [12]", are no longer discarded as another author's study.

- Closing the window while indexing or answering no longer aborts the process. Indexing
  can be cancelled between files; a step that cannot be interrupted gets 5 seconds before
  the app exits.
- When Ollama is not running, is missing the model or times out, the conversation shows
  what to do (in English, Persian or Portuguese) and the question is kept, instead of an
  error dialog with a Python traceback.

### Known limitations
- Validation is lexical and does not do entailment checking. Opposites outside the fixed list (safe/dangerous) and swapped entities without numbers ("A beat B" / "B beat A") are not detected.
- Some correct paraphrases are rejected ("not stable" as "unstable", or numbers restated in a different order). These fall back to a retry or a quoted excerpt.
