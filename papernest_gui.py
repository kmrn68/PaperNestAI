from __future__ import annotations

import os
import sys
import time
import traceback

from pathlib import Path

from PySide6.QtCore import QObject, QThread, QTimer, Qt, Signal, Slot, QByteArray
from PySide6.QtGui import QTextCursor, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit,
    QMainWindow, QMessageBox, QPushButton, QTextEdit, QVBoxLayout,
    QWidget
)

from papernest_engine import (
    AnswerCancelled, CancelToken, OllamaError, SentenceEmbedder, answer_question,
    build_index, describe_ollama_error, describe_outcome, write_trace,
)
from papernest_render import Transcript, load_show_sources, save_show_sources


# How long closing the window waits for background work before the process exits anyway.
SHUTDOWN_GRACE_SECONDS = 5.0

LOGO_SVG = b'''<svg xmlns="http://www.w3.org/2000/svg" width="240" height="190" viewBox="0 0 240 190">
<defs><linearGradient id="blue" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#58b7ff"/><stop offset="1" stop-color="#2446d8"/></linearGradient></defs>
<path d="M35 45 Q78 28 118 55 L118 151 Q76 126 35 139 Z" fill="url(#blue)" stroke="#172b70" stroke-width="5" stroke-linejoin="round"/>
<path d="M122 55 Q162 28 205 45 L205 139 Q163 126 122 151 Z" fill="#fff" stroke="#2446d8" stroke-width="5" stroke-linejoin="round"/>
<path d="M43 57 Q79 46 108 65 M43 77 Q79 66 108 85 M43 97 Q79 86 108 105 M43 117 Q79 106 108 125" fill="none" stroke="#dceeff" stroke-width="4" stroke-linecap="round"/>
<path d="M132 65 Q163 46 197 57 M132 85 Q163 66 197 77 M132 105 Q163 86 197 97 M132 125 Q163 106 197 117" fill="none" stroke="#dceeff" stroke-width="4" stroke-linecap="round"/>
<path d="M83 50 C69 26 91 11 113 24 C128 33 129 51 119 63 C109 75 91 70 82 61 C102 61 110 52 109 42 C100 48 92 50 83 50Z" fill="url(#blue)"/>
<circle cx="111" cy="33" r="3.5" fill="#fff"/><path d="M117 38 l13 4 -12 4" fill="#f4a83d"/>
<path d="M78 76 Q105 94 126 76 Q146 93 166 76 Q157 107 124 113 Q91 106 78 76Z" fill="#eaf5ff" stroke="#2446d8" stroke-width="3"/>
<path d="M86 84 Q106 99 126 84 Q145 99 159 84" fill="none" stroke="#2446d8" stroke-width="3" stroke-linecap="round"/>
<path d="M183 31 l7 -13 M194 37 l14 -5 M70 35 l-8 -10" stroke="#3b82f6" stroke-width="4" stroke-linecap="round"/>
</svg>'''


class LogoWidget(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        renderer = QSvgRenderer(QByteArray(LOGO_SVG))
        pixmap = QPixmap(180, 145)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        renderer.render(painter)
        painter.end()
        self.setPixmap(pixmap)
        self.setFixedSize(190, 150)


class IndexWorker(QObject):
    progress = Signal(int, int, str)
    finished = Signal(object, object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, folder: str):
        super().__init__()
        self.folder = folder
        self._cancel = CancelToken()

    def cancel(self):
        self._cancel.cancel()

    @Slot()
    def run(self):
        try:
            embedder = SentenceEmbedder()
            index = build_index(self.folder, embedder, cancel=self._cancel,
                                progress=lambda done, total, name: self.progress.emit(done, total, name))
        except AnswerCancelled:
            self.cancelled.emit()
        except Exception:
            self.failed.emit(traceback.format_exc())
        else:
            self.finished.emit(index, embedder)


class AskWorker(QObject):
    """Find, check and cite the evidence for a question; the Stop button cancels it."""
    stage = Signal(str)
    finished = Signal(str, object)
    failed = Signal(str)
    cancelled = Signal(str)
    unavailable = Signal(str, str)

    def __init__(self, question: str, index, embedder):
        super().__init__()
        self.question, self.index, self.embedder = question, index, embedder
        self._cancel = CancelToken()

    def cancel(self):
        """Stop the work and close the active Ollama connection."""
        self._cancel.cancel()

    @Slot()
    def run(self):
        try:
            answer = answer_question(
                self.question, self.index, self.embedder,
                cancel=self._cancel, status=self.stage.emit,
            )
        except AnswerCancelled:
            self.cancelled.emit(self.question)
        except OllamaError as exc:
            if self._cancel.is_set():
                self.cancelled.emit(self.question)
            else:
                self.unavailable.emit(self.question, describe_ollama_error(exc, self.question))
        except Exception:
            if self._cancel.is_set():
                self.cancelled.emit(self.question)
            else:
                self.failed.emit(traceback.format_exc())
        else:
            self.finished.emit(self.question, answer)


class PaperNestWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PaperNest AI")
        self.resize(1120, 780)
        self.setMinimumSize(760, 600)

        self.folder: str | None = None
        self.index = self.embedder = None
        self.index_thread = self.ask_thread = None
        self.index_worker = self.ask_worker = None
        self.busy = False
        self.index_count = 0
        self._streaming_answer = False
        self._close_deadline: float | None = None

        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(28, 22, 28, 22)
        layout.setSpacing(16)

        # Simple centered brand header. If the real logo file is present, use it.
        header = QVBoxLayout()
        header.setSpacing(4)
        logo = QLabel()
        logo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # Place your real logo beside this file as papernest_logo.png.
        # The assets/ location and JPG variants are also supported.
        base_dir = Path(__file__).resolve().parent
        logo_candidates = (
            base_dir / "papernest_logo.png",
            base_dir / "papernest_logo.jpg",
            base_dir / "assets" / "papernest_logo.png",
            base_dir / "assets" / "papernest_logo.jpg",
        )
        logo_path = next((candidate for candidate in logo_candidates if candidate.is_file()), None)
        pixmap = QPixmap(str(logo_path)) if logo_path else QPixmap()

        if not pixmap.isNull():
            logo.setPixmap(pixmap.scaled(
                260, 155,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            ))
            logo.setToolTip(f"Logo: {logo_path.name}")
        else:
            # A built-in fallback is shown until the real image is added.
            logo.setPixmap(self._logo_pixmap(100, 80))
            logo.setToolTip("Add papernest_logo.png beside papernest_gui.py to use your logo.")

        logo.setMinimumHeight(90)
        header.addWidget(logo)

        # brand = QLabel('PaperNest <span style="color:#635bff">AI</span>')
        # brand.setObjectName("brandTitle")
        # brand.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # header.addWidget(brand)
        tagline = QLabel("Your private research workspace")
        tagline.setObjectName("tagline")
        tagline.setAlignment(Qt.AlignmentFlag.AlignCenter)
        header.addWidget(tagline)
        layout.addLayout(header)

        # Document folder selector
        folder_card = QFrame()
        folder_card.setObjectName("surface")
        folder_row = QHBoxLayout(folder_card)
        folder_row.setContentsMargins(16, 12, 16, 12)
        folder_row.setSpacing(12)
        folder_info = QVBoxLayout()
        folder_heading = QLabel("Your research library")
        folder_heading.setObjectName("sectionTitle")
        folder_info.addWidget(folder_heading)
        self.folder_label = QLabel("Choose a folder containing PDF and Word papers")
        self.folder_label.setObjectName("muted")
        self.folder_label.setWordWrap(True)
        folder_info.addWidget(self.folder_label)
        folder_row.addLayout(folder_info, 1)
        self.folder_button = QPushButton("Choose folder")
        self.folder_button.setObjectName("secondaryButton")
        self.folder_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.folder_button.clicked.connect(self.choose_folder)
        folder_row.addWidget(self.folder_button)
        layout.addWidget(folder_card)

        # Conversation panel: only final answers are displayed; source list stays hidden.
        answer_card = QFrame()
        answer_card.setObjectName("surface")
        answer_layout = QVBoxLayout(answer_card)
        answer_layout.setContentsMargins(18, 16, 18, 16)
        answer_layout.setSpacing(8)
        answer_heading = QLabel("Conversation")
        answer_heading.setObjectName("sectionTitle")
        answer_layout.addWidget(answer_heading)
        self.answer = QTextEdit()
        self.answer.setObjectName("chatPanel")
        self.answer.setReadOnly(True)
        self.answer.setAcceptRichText(True)
        self.answer.setPlaceholderText("Your answers will appear here.")
        answer_layout.addWidget(self.answer, 1)
        layout.addWidget(answer_card, 1)

        # Question box
        input_card = QFrame()
        input_card.setObjectName("surface")
        input_layout = QVBoxLayout(input_card)
        input_layout.setContentsMargins(14, 14, 14, 14)
        input_layout.setSpacing(10)
        self.question = QLineEdit()
        self.question.setObjectName("questionInput")
        self.question.setPlaceholderText("Ask a question about your papers…")
        self.question.setClearButtonEnabled(True)
        self.question.returnPressed.connect(self.send_question)
        input_layout.addWidget(self.question)

        self.transcript = Transcript()
        self.sources_box = QCheckBox("Show sources / نمایش منابع")
        self.sources_box.setObjectName("sourcesBox")
        self.sources_box.setChecked(load_show_sources())      # default: hidden
        self.sources_box.toggled.connect(self.on_sources_toggled)
        input_layout.addWidget(self.sources_box)

        action_row = QHBoxLayout()
        self.status = QLabel("Choose a folder to get started.")
        self.status.setObjectName("statusBar")
        self.status.setWordWrap(True)
        action_row.addWidget(self.status, 1)
        self.ask_button = QPushButton("Ask PaperNest  ➜")
        self.ask_button.setObjectName("askButton")
        self.ask_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.ask_button.clicked.connect(self.send_question)
        self.ask_button.setEnabled(False)
        action_row.addWidget(self.ask_button)
        self.stop_button = QPushButton("■ Stop")
        self.stop_button.setObjectName("stopButton")
        self.stop_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop_answer)
        action_row.addWidget(self.stop_button)
        input_layout.addLayout(action_row)
        layout.addWidget(input_card)

        # Keep these labels for the indexing callbacks, without adding extra clutter.
        self.index_label = QLabel("0 searchable text chunks")
        self.index_state = QLabel("Waiting for documents")
        self.index_label.hide()
        self.index_state.hide()

        self.setStyleSheet(self.stylesheet())

    @staticmethod
    def _logo_pixmap(width: int, height: int) -> QPixmap:
        renderer = QSvgRenderer(QByteArray(LOGO_SVG))
        pixmap = QPixmap(width, height)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        renderer.render(painter)
        painter.end()
        return pixmap

    @staticmethod
    def section_label(text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("cardHeading")
        return label

    def nav_button(self, icon: str, title: str, subtitle: str, active: bool = False) -> QPushButton:
        button = QPushButton(f"{icon}    {title}\n       {subtitle}")
        button.setObjectName("navActive" if active else "navButton")
        button.setMinimumHeight(58)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        return button

    def set_example(self, question: str):
        self.question.setText(question)
        self.question.setFocus()

    def focus_question(self):
        self.question.setFocus()

    def show_history_info(self):
        QMessageBox.information(self, "Chat history", "Questions and answers from this session remain in the conversation area. Persistent history will be added in a later version.")

    def show_settings_info(self):
        QMessageBox.information(self, "Local settings", "Embedding model: paraphrase-multilingual-MiniLM-L12-v2\nAnswer model: Ollama qwen2.5:3b\n\nThe app currently runs locally on this computer.")

    def choose_folder(self):
        if self.busy:
            return
        folder = QFileDialog.getExistingDirectory(self, "Choose your research documents folder", self.folder or str(Path.home()))
        if not folder:
            return
        self.folder = folder
        self.folder_label.setText(folder)
        self.index = self.embedder = None
        self.transcript.clear()
        self.answer.clear()
        self.index_label.setText("Indexing documents…")
        self.index_state.setText("● Indexing in progress")
        self.index_state.setStyleSheet("color:#b7791f")
        self.start_indexing()

    def start_indexing(self):
        if not self.folder:
            return
        self.busy = True
        self.folder_button.setEnabled(False)
        self.ask_button.setEnabled(False)
        self.status.setText("Indexing PDF and Word documents. The first run may take a while while the local embedding model loads…")
        self.index_thread = QThread(self)
        self.index_worker = IndexWorker(self.folder)
        self.index_worker.moveToThread(self.index_thread)
        self.index_thread.started.connect(self.index_worker.run)
        self.index_worker.progress.connect(self.on_index_progress)
        self.index_worker.finished.connect(self.on_index_finished)
        self.index_worker.failed.connect(self.on_worker_failed)
        self.index_worker.finished.connect(self.index_thread.quit)
        self.index_worker.failed.connect(self.index_thread.quit)
        self.index_worker.cancelled.connect(self.index_thread.quit)
        self.index_thread.finished.connect(self.index_worker.deleteLater)
        self.index_thread.finished.connect(self.index_thread.deleteLater)
        self.index_thread.finished.connect(self.clear_index_thread)
        self.index_thread.start()

    @Slot(int, int, str)
    def on_index_progress(self, done: int, total: int, name: str):
        self.status.setText(f"Indexing document {done + 1}/{total}: {name}" if name else "Finishing index…")

    @Slot(object, object)
    def on_index_finished(self, index, embedder):
        self.index, self.embedder = index, embedder
        self.busy = False
        self.folder_button.setEnabled(True)
        self.ask_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.index_count = len(index)
        self.index_label.setText(f"{len(index)} searchable text chunks")
        if len(index) == 0:
            self.index_state.setText("● No readable text found")
            self.index_state.setStyleSheet("color:#b91c1c")
            details = "No readable PDF text was found."
            if index.no_text_files:
                details += "\nSome PDFs may be scanned and need OCR; Word files may be empty or unreadable."
            if index.errors:
                details += "\n\nFiles with errors:\n" + "\n".join(f"• {n}: {m}" for n, m in index.errors)
            self.status.setText(details)
            return
        self.index_state.setText("● Index ready")
        self.index_state.setStyleSheet("color:#07845b;font-weight:600")
        summary = f"Index ready · {len(index)} searchable text chunks · cache hits {index.cache_hits}, newly indexed {index.cache_misses}."
        if index.no_text_files:
            summary += f" documents with no extractable text: {len(index.no_text_files)}."
        if index.errors:
            summary += f" Files with errors: {len(index.errors)}."
        self.status.setText(summary)
        self.add_message("system", f"Your document collection is ready. I found {len(index)} searchable text chunks. Ask a question in your preferred language.")

    @Slot(str)
    def on_worker_failed(self, details: str):
        self.busy = False
        self._streaming_answer = False
        self._stream_preview_started = False
        self.folder_button.setEnabled(True)
        self.ask_button.setEnabled(self.index is not None)
        self.stop_button.setEnabled(False)
        self.status.setText("Something went wrong. See the error details.")
        QMessageBox.critical(self, "PaperNest AI error", "The operation failed:\n\n" + details[-5000:])

    def send_question(self):
        question = self.question.text().strip()
        if not question or self.busy:
            return
        if self.index is None or self.embedder is None:
            QMessageBox.information(self, "Choose a document folder first", "Choose a folder containing PDF or DOCX files and wait until indexing is complete.")
            return
        self.question.clear()
        self.add_message("user", question)
        self.busy = True
        self._streaming_answer = True
        self.folder_button.setEnabled(False)
        self.ask_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.status.setText("Searching your documents…")
        self.ask_thread = QThread(self)
        self.ask_worker = AskWorker(question, self.index, self.embedder)
        self.ask_worker.moveToThread(self.ask_thread)
        self.ask_thread.started.connect(self.ask_worker.run)
        self.ask_worker.stage.connect(self.on_answer_stage)
        self.ask_worker.finished.connect(self.on_answer_finished)
        self.ask_worker.failed.connect(self.on_worker_failed)
        self.ask_worker.cancelled.connect(self.on_answer_cancelled)
        self.ask_worker.unavailable.connect(self.on_ollama_unavailable)
        self.ask_worker.unavailable.connect(self.ask_thread.quit)
        self.ask_worker.finished.connect(self.ask_thread.quit)
        self.ask_worker.failed.connect(self.ask_thread.quit)
        self.ask_worker.cancelled.connect(self.ask_thread.quit)
        self.ask_thread.finished.connect(self.ask_worker.deleteLater)
        self.ask_thread.finished.connect(self.ask_thread.deleteLater)
        self.ask_thread.finished.connect(self.clear_ask_thread)
        self.ask_thread.start()

    @Slot(str)
    def on_answer_stage(self, message: str):
        if self.busy:
            self.status.setText(f"{message} Press Stop to cancel.")

    @Slot(str, object)
    def on_answer_finished(self, question: str, result):
        self.busy = False
        self._streaming_answer = False
        self._stream_preview_started = False
        self.folder_button.setEnabled(True)
        self.ask_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        outcome = describe_outcome(result)
        if os.environ.get("PAPERNEST_DEBUG"):
            saved = write_trace(result.trace)
            outcome += f"  [debug trace: {saved}]"
        self.status.setText("Ready · " + outcome)
        self.add_message("assistant", result.text, result)

    @Slot()
    def stop_answer(self):
        worker = self.ask_worker
        if worker is None or not self.busy:
            return
        self.stop_button.setEnabled(False)
        self.status.setText("Stopping generation…")
        worker.cancel()

    @Slot(str)
    def on_answer_cancelled(self, question: str):
        self.busy = False
        self._streaming_answer = False
        self._stream_preview_started = False
        self.folder_button.setEnabled(True)
        self.ask_button.setEnabled(self.index is not None)
        self.stop_button.setEnabled(False)
        self.status.setText("Answer generation stopped. You can ask another question.")
        self.add_message("system", "Generation stopped. No partial answer was saved.")

    @Slot(str, str)
    def on_ollama_unavailable(self, question: str, help_text: str):
        """Ollama is off, missing the model or too slow: explain it and keep the question."""
        self.busy = False
        self._streaming_answer = False
        self.folder_button.setEnabled(True)
        self.ask_button.setEnabled(self.index is not None)
        self.stop_button.setEnabled(False)
        self.status.setText("The local model is not available. Your question was kept.")
        if not self.question.text():
            self.question.setText(question)
        self.add_message("system", help_text)

    def closeEvent(self, event):
        """Never destroy a running QThread: cancel the work and close once it has stopped.

        A step that cannot be interrupted (loading the embedding model, for example)
        gets SHUTDOWN_GRACE_SECONDS; after that the process exits. Cache files are
        written atomically, so this cannot leave a half-written entry in use.
        """
        running = [t for t in (self.index_thread, self.ask_thread) if t is not None and t.isRunning()]
        if not running:
            event.accept()
            return
        event.ignore()
        if self._close_deadline is not None:
            return
        for worker in (self.index_worker, self.ask_worker):
            if worker is not None:
                worker.cancel()
        self._close_deadline = time.monotonic() + SHUTDOWN_GRACE_SECONDS
        self.hide()
        QTimer.singleShot(100, self._finish_close)

    def _finish_close(self):
        threads = (self.index_thread, self.ask_thread)
        if not any(t is not None and t.isRunning() for t in threads):
            self.close()
            QApplication.instance().quit()
        elif time.monotonic() >= self._close_deadline:
            os._exit(0)
        else:
            QTimer.singleShot(100, self._finish_close)

    def add_message(self, role: str, text: str, answer=None):
        """Store the message and draw the conversation with the current setting."""
        self.transcript.add(role, text, answer)
        self.render_conversation()

    def render_conversation(self):
        self.answer.setHtml(self.transcript.html(self.sources_box.isChecked()))
        cursor = self.answer.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        self.answer.setTextCursor(cursor)
        self.answer.ensureCursorVisible()

    @Slot(bool)
    def on_sources_toggled(self, checked: bool):
        """Only redraws the stored answers: nothing is re-indexed or regenerated."""
        save_show_sources(checked)
        self.render_conversation()

    @Slot()
    def clear_index_thread(self):
        self.index_thread = self.index_worker = None

    @Slot()
    def clear_ask_thread(self):
        self.ask_thread = self.ask_worker = None

    @staticmethod
    def stylesheet() -> str:
        return r"""
        QMainWindow, QWidget#root {
            background: #f5f8fd;
            color: #17243b;
            font-family: 'Segoe UI';
            font-size: 14px;
        }
        QLabel { color: #17243b; }
        QLabel#brandTitle {
            color: #102344;
            font-size: 30px;
            font-weight: 800;
            padding-top: 0px;
        }
        QLabel#tagline { color: #64748b; font-size: 14px; padding-bottom: 4px; }
        QFrame#surface {
            background: #ffffff;
            border: 1px solid #dce5f2;
            border-radius: 16px;
        }
        QLabel#sectionTitle {
            color: #17243b;
            font-size: 15px;
            font-weight: 700;
        }
        QLabel#muted { color: #64748b; font-size: 12px; }
        QLabel#statusBar { color: #64748b; font-size: 12px; padding: 2px; }
        QTextEdit#chatPanel {
            background: #ffffff;
            color: #17243b;
            border: none;
            padding: 6px;
            selection-background-color: #dbeafe;
            font-size: 14px;
        }
        QLineEdit#questionInput {
            background: #fbfdff;
            color: #17243b;
            border: 1px solid #d5dfef;
            border-radius: 11px;
            padding: 14px 15px;
            font-size: 14px;
        }
        QLineEdit#questionInput:focus { border: 1px solid #4f7df3; }
        QPushButton#secondaryButton {
            background: #edf4ff;
            color: #2149a6;
            border: 1px solid #d5e3fb;
            border-radius: 10px;
            padding: 11px 16px;
            font-weight: 600;
        }
        QPushButton#secondaryButton:hover { background: #e2edff; }
        QCheckBox#sourcesBox { color: #475569; spacing: 8px; }
        QPushButton#askButton {
            background: #2457c5;
            color: white;
            border: none;
            border-radius: 10px;
            padding: 12px 20px;
            font-weight: 700;
        }
        QPushButton#askButton:hover { background: #1948ad; }
        QPushButton#stopButton {
            background: #fff1f2;
            color: #be123c;
            border: 1px solid #fecdd3;
            border-radius: 10px;
            padding: 11px 16px;
            font-weight: 700;
        }
        QPushButton#stopButton:hover { background: #ffe4e6; }
        QPushButton#stopButton:disabled { background: #f8fafc; color: #94a3b8; border-color: #e2e8f0; }
        QPushButton#askButton:disabled, QPushButton#secondaryButton:disabled {
            background: #a7b9df;
            color: #f8fbff;
        }
        """


def main():
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyle("Fusion")
    window = PaperNestWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
