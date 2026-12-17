"""Window-level regression tests. They run Qt offscreen, each scenario in its own process.

Skipped when PySide6 is not installed.
"""

import importlib.util
import os
import subprocess
import sys
import textwrap
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent

PRELUDE = """
import os, sys, time, tempfile
sys.path.insert(0, sys.argv[1])
os.environ["LOCALAPPDATA"] = tempfile.mkdtemp()      # keep settings and cache away from the user's
import numpy as np
import papernest_engine as E
import papernest_gui as G
from PySide6.QtWidgets import QApplication, QMessageBox
from PySide6.QtCore import QTimer
app = QApplication([])
w = G.PaperNestWindow()
w.show()
"""


@unittest.skipUnless(importlib.util.find_spec("PySide6"), "PySide6 is not installed")
class WindowTests(unittest.TestCase):
    def run_scenario(self, body):
        return subprocess.run(
            [sys.executable, "-c", PRELUDE + textwrap.dedent(body), str(HERE)],
            env={**os.environ, "QT_QPA_PLATFORM": "offscreen"},
            capture_output=True, text=True, encoding="utf-8", timeout=40,
        )

    def test_closing_while_indexing_waits_for_a_cancellable_worker(self):
        result = self.run_scenario("""
            def slow_index(folder, embedder, progress=None, cancel=None):
                for _ in range(300):
                    if cancel:
                        cancel.raise_if_set()
                    time.sleep(0.1)
            G.SentenceEmbedder = lambda: None
            G.build_index = slow_index
            w.folder = "."
            w.start_indexing()
            QTimer.singleShot(800, w.close)
            started = time.time()
            code = app.exec()
            assert time.time() - started < 4, "cancellation was not prompt"
            assert w.index_thread is None or not w.index_thread.isRunning()
            print("clean exit")
        """)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("clean exit", result.stdout)
        self.assertNotIn("Destroyed while thread", result.stderr)

    def test_closing_while_a_worker_cannot_stop_still_exits_cleanly(self):
        result = self.run_scenario("""
            G.SHUTDOWN_GRACE_SECONDS = 1.0
            G.SentenceEmbedder = lambda: None
            G.build_index = lambda *a, **k: time.sleep(30)
            w.folder = "."
            w.start_indexing()
            QTimer.singleShot(800, w.close)
            app.exec()
        """)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("Destroyed while thread", result.stderr)

    def test_ollama_not_running_shows_instructions_and_keeps_the_question(self):
        result = self.run_scenario("""
            def down(*a, **k):
                E.call_ollama("x", url="http://127.0.0.1:9/api/generate")
            G.answer_question = down
            dialogs = []
            QMessageBox.critical = lambda *a: dialogs.append(a)
            w.index, w.embedder = object(), object()
            w.question.setText("What is the main goal?")
            w.send_question()
            def check():
                if w.busy:
                    return QTimer.singleShot(100, check)
                QTimer.singleShot(300, app.quit)
                text = w.answer.toPlainText()
                assert not dialogs, dialogs
                assert "Ollama" in text and "Traceback" not in text, text
                assert w.question.text() == "What is the main goal?"
                assert w.ask_button.isEnabled()
                print("friendly")
            QTimer.singleShot(300, check)
            app.exec()
        """)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("friendly", result.stdout, result.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
