
import sys

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QTextEdit,
    QLineEdit,
    QPushButton,
    QFileDialog,
)

class PaperNestWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("PaperNest AI — Research Assistant")
        self.resize(950, 700)

        central = QWidget()
        self.setCentralWidget(central)

        layout = QVBoxLayout(central)

        title = QLabel("PaperNest AI")
        title.setStyleSheet("font-size: 26px; font-weight: bold;")
        layout.addWidget(title)

        subtitle = QLabel(
            "Your private, multilingual research assistant"
        )
        layout.addWidget(subtitle)

        folder_row = QHBoxLayout()
        self.folder_label = QLabel("PDF folder: not selected")
        folder_button = QPushButton("Choose PDF folder")
        folder_button.clicked.connect(self.choose_folder)

        folder_row.addWidget(self.folder_label, 1)
        folder_row.addWidget(folder_button)
        layout.addLayout(folder_row)

        self.answer = QTextEdit()
        self.answer.setReadOnly(True)
        self.answer.setPlaceholderText(
            "Answers and document citations will appear here."
        )
        layout.addWidget(self.answer, 1)

        question_row = QHBoxLayout()

        self.question = QLineEdit()
        self.question.setPlaceholderText(
            "Ask in Persian, English, or Portuguese..."
        )
        self.question.setClearButtonEnabled(True)
        self.question.returnPressed.connect(self.send_question)

        send_button = QPushButton("Ask")
        send_button.clicked.connect(self.send_question)

        question_row.addWidget(self.question, 1)
        question_row.addWidget(send_button)
        layout.addLayout(question_row)

        self.status = QLabel("GUI ready — semantic search not connected yet")
        layout.addWidget(self.status)

        self.setStyleSheet("""
            QMainWindow { background: #f5f7fb; }
            QWidget { font-size: 14px; }
            QTextEdit, QLineEdit {
                background: white;
                border: 1px solid #cbd5e1;
                border-radius: 7px;
                padding: 9px;
            }
            QPushButton {
                background: #2457c5;
                color: white;
                border: none;
                border-radius: 7px;
                padding: 10px 15px;
            }
            QPushButton:hover { background: #17439f; }
        """)

    def choose_folder(self):
        folder = QFileDialog.getExistingDirectory(
            self, "Choose your research PDF folder"
        )
        if folder:
            self.folder_label.setText(f"PDF folder: {folder}")
            self.status.setText("Folder selected")

    def send_question(self):
        text = self.question.text().strip()
        if not text:
            return

        self.answer.append(f"You: {text}")
        self.answer.append(
            "The graphical interface is working. "
            "Document search will be connected in the next step.\n"
        )
        self.question.clear()


app = QApplication.instance() or QApplication(sys.argv)
window = PaperNestWindow()
window.show()

if __name__ == "__main__":
    app.exec()
