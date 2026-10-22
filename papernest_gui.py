from __future__ import annotations

import html
import sys
import traceback
from pathlib import Path

from PySide6.QtCore import QObject, QThread, Qt, Signal, Slot, QByteArray
from PySide6.QtGui import QTextCursor, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QApplication, QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit,
    QMainWindow, QMessageBox, QPushButton, QTextEdit, QVBoxLayout,
    QWidget, QSizePolicy, QSpacerItem
)

from papernest_engine import SentenceEmbedder, build_index, answer_question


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

    def __init__(self, folder: str):
        super().__init__()
        self.folder = folder

    @Slot()
    def run(self):
        try:
            embedder = SentenceEmbedder()
            index = build_index(self.folder, embedder,
                                progress=lambda done, total, name: self.progress.emit(done, total, name))
            self.finished.emit(index, embedder)
        except Exception:
            self.failed.emit(traceback.format_exc())


class AskWorker(QObject):
    finished = Signal(str, object)
    failed = Signal(str)

    def __init__(self, question: str, index, embedder):
        super().__init__()
        self.question, self.index, self.embedder = question, index, embedder

    @Slot()
    def run(self):
        try:
            self.finished.emit(self.question, answer_question(self.question, self.index, self.embedder))
        except Exception:
            self.failed.emit(traceback.format_exc())


class PaperNestWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PaperNest AI — Research Assistant")
        self.resize(1280, 850)
        self.setMinimumSize(820, 620)

        self.folder: str | None = None
        self.index = self.embedder = None
        self.index_thread = self.ask_thread = None
        self.index_worker = self.ask_worker = None
        self.busy = False
        self.index_count = 0

        root = QWidget()
        self.setCentralWidget(root)
        outer = QHBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Left navigation / local status sidebar
        self.sidebar = QFrame()
        self.sidebar.setObjectName("sidebar")
        self.sidebar.setFixedWidth(225)
        side = QVBoxLayout(self.sidebar)
        side.setContentsMargins(17, 22, 17, 18)
        side.setSpacing(12)

        brand_row = QHBoxLayout()
        small_logo = LogoWidget()
        small_logo.setFixedSize(54, 46)
        small_logo.setPixmap(self._logo_pixmap(52, 44))
        brand_row.addWidget(small_logo)
        brand_text = QVBoxLayout()
        brand = QLabel('PaperNest <span style="color:#4f7df3">AI</span>')
        brand.setObjectName("brand")
        brand_sub = QLabel("RESEARCH ASSISTANT")
        brand_sub.setObjectName("brandSub")
        brand_text.addWidget(brand)
        brand_text.addWidget(brand_sub)
        brand_row.addLayout(brand_text)
        side.addLayout(brand_row)
        side.addSpacing(15)

        self.home_button = self.nav_button("⌂", "Home", "Start a new search", True)
        self.docs_button = self.nav_button("▤", "Documents", "Select PDF folder")
        self.history_button = self.nav_button("◷", "Chat History", "View this session")
        self.settings_button = self.nav_button("⚙", "Settings", "Local model information")
        for button in (self.home_button, self.docs_button, self.history_button, self.settings_button):
            side.addWidget(button)
        self.docs_button.clicked.connect(self.choose_folder)
        self.home_button.clicked.connect(self.focus_question)
        self.history_button.clicked.connect(self.show_history_info)
        self.settings_button.clicked.connect(self.show_settings_info)
        side.addSpacing(10)

        self.folder_card = QFrame()
        self.folder_card.setObjectName("sideCard")
        fc = QVBoxLayout(self.folder_card)
        fc.setContentsMargins(12, 13, 12, 12)
        fc.setSpacing(7)
        fc.addWidget(self.section_label("▣  DOCUMENT COLLECTION"))
        self.folder_label = QLabel("No folder selected yet")
        self.folder_label.setObjectName("muted")
        self.folder_label.setWordWrap(True)
        fc.addWidget(self.folder_label)
        self.index_label = QLabel("0 searchable chunks")
        self.index_label.setObjectName("muted")
        fc.addWidget(self.index_label)
        self.index_state = QLabel("● Waiting for PDFs")
        self.index_state.setObjectName("statusMuted")
        fc.addWidget(self.index_state)
        self.folder_button = QPushButton("Choose PDF folder")
        self.folder_button.setObjectName("secondaryButton")
        self.folder_button.clicked.connect(self.choose_folder)
        fc.addWidget(self.folder_button)
        side.addWidget(self.folder_card)

        self.model_card = QFrame()
        self.model_card.setObjectName("sideCard")
        mc = QVBoxLayout(self.model_card)
        mc.setContentsMargins(12, 13, 12, 12)
        mc.setSpacing(6)
        mc.addWidget(self.section_label("◉  LOCAL AI MODEL"))
        mc.addWidget(QLabel("Ollama · qwen2.5:3b"))
        local_note = QLabel("Runs on this computer. Your documents are not uploaded by this app.")
        local_note.setObjectName("muted")
        local_note.setWordWrap(True)
        mc.addWidget(local_note)
        side.addWidget(self.model_card)
        side.addItem(QSpacerItem(10, 10, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding))
        privacy = QLabel("🔒  PRIVATE BY DESIGN\nLocal PDFs · Local embeddings")
        privacy.setObjectName("privacyNote")
        privacy.setWordWrap(True)
        side.addWidget(privacy)
        outer.addWidget(self.sidebar)

        # Main content
        main = QWidget()
        main.setObjectName("mainArea")
        main_layout = QVBoxLayout(main)
        main_layout.setContentsMargins(20, 16, 20, 16)
        main_layout.setSpacing(14)
        outer.addWidget(main, 1)

        topbar = QHBoxLayout()
        topbar.addWidget(QLabel("YOUR PERSONAL RESEARCH WORKSPACE"))
        topbar.addStretch(1)
        self.language_badge = QLabel("◎  Auto-detect language")
        self.language_badge.setObjectName("topBadge")
        topbar.addWidget(self.language_badge)
        main_layout.addLayout(topbar)

        self.welcome = QWidget()
        welcome_layout = QVBoxLayout(self.welcome)
        welcome_layout.setContentsMargins(0, 0, 0, 0)
        welcome_layout.setSpacing(8)
        welcome_layout.addWidget(LogoWidget(), 0, Qt.AlignmentFlag.AlignHCenter)
        hero = QLabel('PaperNest <span style="color:#2f63df">AI</span>')
        hero.setObjectName("heroTitle")
        hero.setAlignment(Qt.AlignmentFlag.AlignCenter)
        welcome_layout.addWidget(hero)
        tagline = QLabel("Your private, multilingual research assistant")
        tagline.setObjectName("heroSubtitle")
        tagline.setAlignment(Qt.AlignmentFlag.AlignCenter)
        welcome_layout.addWidget(tagline)

        feature_row = QHBoxLayout()
        feature_row.setSpacing(10)
        for icon, title, detail in [
            ("▤", "Search your PDFs", "Answers grounded in your files"),
            ("文", "Ask in any language", "Persian · English · Portuguese"),
            ("♢", "Private by design", "Local model and local documents"),
        ]:
            card = QFrame()
            card.setObjectName("featureCard")
            cl = QVBoxLayout(card)
            cl.setContentsMargins(12, 11, 12, 11)
            icon_label = QLabel(icon)
            icon_label.setObjectName("featureIcon")
            name_label = QLabel(title)
            name_label.setObjectName("featureTitle")
            detail_label = QLabel(detail)
            detail_label.setObjectName("muted")
            detail_label.setWordWrap(True)
            cl.addWidget(icon_label)
            cl.addWidget(name_label)
            cl.addWidget(detail_label)
            feature_row.addWidget(card, 1)
        welcome_layout.addLayout(feature_row)

        examples_header = QHBoxLayout()
        examples_title = QLabel("Try a sample question")
        examples_title.setObjectName("sectionTitle")
        examples_header.addWidget(examples_title)
        examples_header.addStretch(1)
        examples_header.addWidget(QLabel("Choose one to fill the question box ↓"))
        welcome_layout.addLayout(examples_header)
        examples = QHBoxLayout()
        examples.setSpacing(10)
        example_items = [
            ("فارسی", "هدف اصلی این پژوهش چیست؟", "#eaf1ff"),
            ("English", "What are the main contributions of this research?", "#eaf9f1"),
            ("Português", "Qual é o principal objetivo desta pesquisa?", "#fff5e7"),
        ]
        for language, question, bg in example_items:
            card = QFrame()
            card.setObjectName("exampleCard")
            card.setStyleSheet(f"QFrame#exampleCard {{ background:{bg}; border:1px solid #dbe6f7; border-radius:11px; }}")
            card_layout = QVBoxLayout(card)
            card_layout.setContentsMargins(10, 9, 10, 9)
            card_layout.setSpacing(5)
            language_label = QLabel(language)
            language_label.setObjectName("exampleLanguage")
            question_label = QLabel(question)
            question_label.setObjectName("exampleQuestion")
            question_label.setWordWrap(True)
            card_layout.addWidget(language_label)
            card_layout.addWidget(question_label)
            card.setCursor(Qt.CursorShape.PointingHandCursor)
            card.mousePressEvent = lambda event, q=question: self.set_example(q)
            examples.addWidget(card, 1)
        welcome_layout.addLayout(examples)
        main_layout.addWidget(self.welcome)

        self.answer = QTextEdit()
        self.answer.setObjectName("chatPanel")
        self.answer.setReadOnly(True)
        self.answer.setAcceptRichText(True)
        self.answer.setPlaceholderText("Your answers and source citations will appear here.")
        self.answer.setMinimumHeight(110)
        main_layout.addWidget(self.answer, 1)

        input_card = QFrame()
        input_card.setObjectName("inputCard")
        input_layout = QVBoxLayout(input_card)
        input_layout.setContentsMargins(14, 12, 14, 12)
        input_layout.setSpacing(9)
        self.question = QLineEdit()
        self.question.setObjectName("questionInput")
        self.question.setPlaceholderText("Ask about your papers in Persian, English, Portuguese, or another language…")
        self.question.setClearButtonEnabled(True)
        self.question.returnPressed.connect(self.send_question)
        input_layout.addWidget(self.question)
        bottom_row = QHBoxLayout()
        bottom_row.addWidget(QLabel("⌕  Answers include source filenames and PDF page numbers"))
        bottom_row.addStretch(1)
        self.ask_button = QPushButton("➤   Ask PaperNest")
        self.ask_button.setObjectName("askButton")
        self.ask_button.clicked.connect(self.send_question)
        bottom_row.addWidget(self.ask_button)
        input_layout.addLayout(bottom_row)
        main_layout.addWidget(input_card)

        self.status = QLabel("Ready to begin · Choose a folder containing your PDFs.")
        self.status.setObjectName("statusBar")
        self.status.setWordWrap(True)
        main_layout.addWidget(self.status)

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
        folder = QFileDialog.getExistingDirectory(self, "Choose your research PDF folder", self.folder or str(Path.home()))
        if not folder:
            return
        self.folder = folder
        self.folder_label.setText(folder)
        self.index = self.embedder = None
        self.answer.clear()
        self.index_label.setText("Indexing PDFs…")
        self.index_state.setText("● Indexing in progress")
        self.index_state.setStyleSheet("color:#b7791f")
        self.start_indexing()

    def start_indexing(self):
        if not self.folder:
            return
        self.busy = True
        self.folder_button.setEnabled(False)
        self.ask_button.setEnabled(False)
        self.status.setText("Indexing PDFs. The first run may take a while while the local embedding model loads…")
        self.index_thread = QThread(self)
        self.index_worker = IndexWorker(self.folder)
        self.index_worker.moveToThread(self.index_thread)
        self.index_thread.started.connect(self.index_worker.run)
        self.index_worker.progress.connect(self.on_index_progress)
        self.index_worker.finished.connect(self.on_index_finished)
        self.index_worker.failed.connect(self.on_worker_failed)
        self.index_worker.finished.connect(self.index_thread.quit)
        self.index_worker.failed.connect(self.index_thread.quit)
        self.index_thread.finished.connect(self.index_worker.deleteLater)
        self.index_thread.finished.connect(self.index_thread.deleteLater)
        self.index_thread.finished.connect(self.clear_index_thread)
        self.index_thread.start()

    @Slot(int, int, str)
    def on_index_progress(self, done: int, total: int, name: str):
        self.status.setText(f"Indexing PDF {done + 1}/{total}: {name}" if name else "Finishing index…")

    @Slot(object, object)
    def on_index_finished(self, index, embedder):
        self.index, self.embedder = index, embedder
        self.busy = False
        self.folder_button.setEnabled(True)
        self.ask_button.setEnabled(True)
        self.index_count = len(index)
        self.index_label.setText(f"{len(index)} searchable text chunks")
        if len(index) == 0:
            self.index_state.setText("● No readable text found")
            self.index_state.setStyleSheet("color:#b91c1c")
            details = "No readable PDF text was found."
            if index.no_text_files:
                details += "\nSome PDFs may be scanned and need OCR."
            if index.errors:
                details += "\n\nFiles with errors:\n" + "\n".join(f"• {n}: {m}" for n, m in index.errors)
            self.status.setText(details)
            return
        self.index_state.setText("● Index ready")
        self.index_state.setStyleSheet("color:#07845b;font-weight:600")
        summary = f"Index ready · {len(index)} searchable text chunks · cache hits {index.cache_hits}, newly indexed {index.cache_misses}."
        if index.no_text_files:
            summary += f" PDFs that may need OCR: {len(index.no_text_files)}."
        if index.errors:
            summary += f" Files with errors: {len(index.errors)}."
        self.status.setText(summary)
        self.add_message("system", f"Your document collection is ready. I found {len(index)} searchable text chunks. Ask a question in your preferred language.")

    @Slot(str)
    def on_worker_failed(self, details: str):
        self.busy = False
        self.folder_button.setEnabled(True)
        self.ask_button.setEnabled(self.index is not None)
        self.status.setText("Something went wrong. See the error details.")
        QMessageBox.critical(self, "PaperNest AI error", "The operation failed:\n\n" + details[-5000:])

    def send_question(self):
        question = self.question.text().strip()
        if not question or self.busy:
            return
        if self.index is None or self.embedder is None:
            QMessageBox.information(self, "Choose a PDF folder first", "Choose a folder and wait until indexing is complete.")
            return
        self.question.clear()
        self.add_message("user", question)
        self.busy = True
        self.folder_button.setEnabled(False)
        self.ask_button.setEnabled(False)
        self.status.setText("Searching your documents and preparing an answer…")
        self.ask_thread = QThread(self)
        self.ask_worker = AskWorker(question, self.index, self.embedder)
        self.ask_worker.moveToThread(self.ask_thread)
        self.ask_thread.started.connect(self.ask_worker.run)
        self.ask_worker.finished.connect(self.on_answer_finished)
        self.ask_worker.failed.connect(self.on_worker_failed)
        self.ask_worker.finished.connect(self.ask_thread.quit)
        self.ask_worker.failed.connect(self.ask_thread.quit)
        self.ask_thread.finished.connect(self.ask_worker.deleteLater)
        self.ask_thread.finished.connect(self.ask_thread.deleteLater)
        self.ask_thread.finished.connect(self.clear_ask_thread)
        self.ask_thread.start()

    @Slot(str, object)
    def on_answer_finished(self, question: str, result):
        self.busy = False
        self.folder_button.setEnabled(True)
        self.ask_button.setEnabled(True)
        self.status.setText("Ready · Answer generated locally.")
        self.add_message("assistant", result.text, result.sources)

    def add_message(self, role: str, text: str, sources=None):
        safe_text = html.escape(text).replace("\n", "<br>")
        rtl = self.contains_rtl(text)
        direction = "rtl" if rtl else "ltr"
        align = "right" if rtl else "left"
        if role == "user":
            heading, color = "You", "#2859c5"
        elif role == "assistant":
            heading, color = "PaperNest AI", "#087f70"
        else:
            heading, color = "PaperNest AI", "#64748b"
        block = (f'<p style="margin:12px 0 4px;color:{color};font-weight:700;font-size:14px">{heading}</p>'
                 f'<p dir="{direction}" style="text-align:{align};line-height:1.65;margin-top:3px">{safe_text}</p>')
        if sources:
            block += '<p style="color:#46546b;font-weight:700;margin-bottom:3px">Sources</p><ul style="margin-top:2px">'
            for number, item in enumerate(sources, start=1):
                chunk = item.chunk
                block += (f'<li>[Source {number}] {html.escape(chunk.file)} — PDF page {chunk.page} '
                          f'(similarity {item.score:.3f})</li>')
            block += '</ul>'
        cursor = self.answer.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        cursor.insertHtml(block + '<hr style="color:#e2e8f0">')
        self.answer.setTextCursor(cursor)
        self.answer.ensureCursorVisible()

    @staticmethod
    def contains_rtl(text: str) -> bool:
        return any("\u0590" <= c <= "\u08ff" or "\ufb1d" <= c <= "\ufdff" or "\ufe70" <= c <= "\ufeff" for c in text)

    @Slot()
    def clear_index_thread(self):
        self.index_thread = self.index_worker = None

    @Slot()
    def clear_ask_thread(self):
        self.ask_thread = self.ask_worker = None

    @staticmethod
    def stylesheet() -> str:
        return r"""
        QMainWindow, QWidget#mainArea { background:#f5f8fe; color:#14213d; font-family:'Segoe UI'; font-size:13px; }
        QFrame#sidebar { background:#111c31; color:#e8eefb; }
        QLabel#brand { color:#f8fbff; font-size:19px; font-weight:800; }
        QLabel#brandSub { color:#93a5c4; font-size:9px; letter-spacing:1px; }
        QLabel#muted { color:#8190aa; font-size:11px; }
        QLabel#statusMuted { color:#c3cee0; font-size:11px; }
        QLabel#cardHeading { color:#91a4c5; font-size:10px; font-weight:700; }
        QFrame#sideCard { background:#1b2941; border:1px solid #2b3a55; border-radius:13px; color:#eef4ff; }
        QLabel#privacyNote { color:#9fb1cd; background:#1b2941; border:1px solid #2b3a55; border-radius:10px; padding:12px; font-size:11px; }
        QPushButton#navButton, QPushButton#navActive { text-align:left; border-radius:10px; padding:10px 12px; font-size:12px; }
        QPushButton#navButton { color:#c9d4e7; background:transparent; }
        QPushButton#navButton:hover { background:#1b2b48; }
        QPushButton#navActive { color:white; background:#2e65e9; font-weight:600; }
        QPushButton#secondaryButton { color:#d9e5ff; background:#253a5d; border:1px solid #3c5580; border-radius:8px; padding:9px; }
        QPushButton#secondaryButton:hover { background:#304b76; }
        QLabel#topBadge { color:#4b5c78; background:white; border:1px solid #dce5f3; border-radius:14px; padding:8px 12px; }
        QLabel { color:#243653; }
        QLabel#exampleLanguage { color:#203454; font-weight:700; font-size:12px; }
        QLabel#exampleQuestion { color:#344866; font-size:11px; }
        QLabel#heroTitle { font-size:32px; font-weight:800; color:#111a31; }
        QLabel#heroSubtitle { color:#66758e; font-size:16px; padding-bottom:6px; }
        QFrame#featureCard { background:white; border:1px solid #e0e8f5; border-radius:12px; }
        QLabel#featureIcon { color:#3268e8; font-size:20px; font-weight:700; }
        QLabel#featureTitle { color:#192b4a; font-size:12px; font-weight:700; }
        QLabel#sectionTitle { font-size:15px; font-weight:700; color:#1d2b46; }
        QFrame#exampleCard:hover { border:1px solid #80a5ff; }
        QTextEdit#chatPanel { background:white; color:#172744; border:1px solid #dce5f2; border-radius:12px; padding:13px; selection-background-color:#cbdcff; }
        QFrame#inputCard { background:white; border:1px solid #d7e2f3; border-radius:15px; }
        QLineEdit#questionInput { background:#fbfdff; color:#15213a; border:1px solid #dbe5f4; border-radius:10px; padding:14px; font-size:14px; }
        QLineEdit#questionInput:focus { border:1px solid #4d7cf0; }
        QPushButton#askButton { background:#2d63e5; color:white; border:none; border-radius:10px; padding:12px 20px; font-weight:700; }
        QPushButton#askButton:hover { background:#1e4fc5; }
        QPushButton#askButton:disabled, QPushButton#secondaryButton:disabled { background:#8ca6dc; color:#f4f7ff; }
        QLabel#statusBar { color:#687891; padding:2px 4px; font-size:11px; }
        """


def main():
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyle("Fusion")
    window = PaperNestWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
