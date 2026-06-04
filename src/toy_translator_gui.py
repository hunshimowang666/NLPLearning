"""
Tatoeba Transformer 翻译器 GUI。

运行:
    python src/toy_translator_gui.py

点运行后会自动完成:
    1. 检查 data/opus_opensubtitles_en_zh_cn_500k.tsv 是否存在
    2. 不存在就从 OPUS OpenSubtitles 下载并抽取 500000 条 eng -> zh_CN 句对
    3. 检查 models/opus_opensubtitles_en_zh_cn_500k.pt 是否存在
    4. 不存在就训练并保存
    5. 加载模型，在 GUI 中输入英文试译中文
"""

from __future__ import annotations

import threading
import tkinter as tk
from pathlib import Path
from tkinter import ttk

from prepare_opus_parallel import OPUS_OPENSUBTITLES_URL, download, extract_moses_zip
from train_parallel_translator import (
    DEVICE,
    load_checkpoint,
    save_checkpoint,
    train_from_corpus,
    translate,
)


MAX_PAIRS = 500000
EPOCHS = 50
BATCH_SIZE = 64
LEARNING_RATE = 3e-4

CORPUS_PATH = Path("data/opus_opensubtitles_en_zh_cn_500k.tsv")
CACHE_DIR = Path("data/opus_cache")
MODEL_PATH = Path("models/opus_opensubtitles_en_zh_cn_500k.pt")


class TranslatorApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Tatoeba Transformer Translator")
        self.root.geometry("820x560")
        self.root.minsize(720, 460)

        self.model = None
        self.src_vocab = None
        self.tgt_vocab = None

        self.status_var = tk.StringVar(value="Starting...")
        self.input_var = tk.StringVar(value="i love you")

        self._build_ui()
        self._set_ready(False)

        worker = threading.Thread(target=self._prepare_model, daemon=True)
        worker.start()

    def _build_ui(self) -> None:
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(3, weight=1)

        header = ttk.Label(
            self.root,
            text="Tatoeba Transformer Translator",
            font=("Segoe UI", 18, "bold"),
        )
        header.grid(row=0, column=0, sticky="w", padx=24, pady=(22, 8))

        status = ttk.Label(self.root, textvariable=self.status_var, wraplength=740)
        status.grid(row=1, column=0, sticky="ew", padx=24, pady=(0, 14))

        input_frame = ttk.Frame(self.root)
        input_frame.grid(row=2, column=0, sticky="ew", padx=24)
        input_frame.columnconfigure(0, weight=1)

        self.entry = ttk.Entry(input_frame, textvariable=self.input_var, font=("Segoe UI", 13))
        self.entry.grid(row=0, column=0, sticky="ew")
        self.entry.bind("<Return>", lambda _event: self.translate_current())

        self.button = ttk.Button(input_frame, text="Translate", command=self.translate_current)
        self.button.grid(row=0, column=1, padx=(10, 0))

        body = ttk.Frame(self.root)
        body.grid(row=3, column=0, sticky="nsew", padx=24, pady=18)
        body.columnconfigure(0, weight=1)
        body.rowconfigure(1, weight=1)
        body.rowconfigure(3, weight=1)

        ttk.Label(body, text="Translation").grid(row=0, column=0, sticky="w")
        self.output = tk.Text(body, height=5, wrap="word", font=("Segoe UI", 15))
        self.output.grid(row=1, column=0, sticky="nsew", pady=(6, 18))
        self.output.configure(state="disabled")

        ttk.Label(body, text="Notes").grid(row=2, column=0, sticky="w")
        self.notes = tk.Text(body, height=9, wrap="word", font=("Consolas", 10))
        self.notes.grid(row=3, column=0, sticky="nsew", pady=(6, 0))
        self.notes.insert("1.0", self._notes_text())
        self.notes.configure(state="disabled")

    def _notes_text(self) -> str:
        return "\n".join(
            [
                "This GUI uses OPUS OpenSubtitles en -> zh_CN.",
                "If the TSV is missing, it downloads a ~594MB OPUS zip and extracts 500000 sentence pairs.",
                "If the model checkpoint is missing, it trains and saves models/opus_opensubtitles_en_zh_cn_500k.pt.",
                "",
                "Try English input:",
                "i love you",
                "where are you",
                "this is a book",
                "i don't know",
                "",
                "This is still a small teaching model, not a production translator.",
            ]
        )

    def _set_status(self, text: str) -> None:
        self.root.after(0, lambda: self.status_var.set(text))

    def _set_ready(self, ready: bool) -> None:
        state = "normal" if ready else "disabled"
        self.entry.configure(state=state)
        self.button.configure(state=state)
        if ready:
            self.entry.focus_set()

    def _set_output(self, text: str) -> None:
        self.output.configure(state="normal")
        self.output.delete("1.0", "end")
        self.output.insert("1.0", text)
        self.output.configure(state="disabled")

    def _ensure_corpus(self) -> None:
        if CORPUS_PATH.exists() and CORPUS_PATH.stat().st_size > 0:
            self._set_status(f"Corpus ready: {CORPUS_PATH}")
            return

        self._set_status("Downloading OPUS OpenSubtitles zip. This is about 594MB...")
        archive = CACHE_DIR / "OPUS-OpenSubtitles-v2024-en-zh_CN.txt.zip"
        download(OPUS_OPENSUBTITLES_URL, archive)

        self._set_status("Extracting 500000 eng -> zh_CN sentence pairs...")
        extract_moses_zip(
            archive,
            CORPUS_PATH,
            MAX_PAIRS,
            max_src_chars=180,
            max_tgt_chars=120,
        )

    def _prepare_model(self) -> None:
        try:
            self._ensure_corpus()
            if MODEL_PATH.exists():
                self._set_status(f"Loading saved model: {MODEL_PATH}")
                model, src_vocab, tgt_vocab, metadata = load_checkpoint(MODEL_PATH)
            else:
                self._set_status(
                    f"Training on {MAX_PAIRS} OPUS pairs for {EPOCHS} epochs on {DEVICE}..."
                )

                def progress(epoch: int, loss: float) -> None:
                    if epoch == 1 or epoch % 10 == 0:
                        self._set_status(
                            f"Training on {DEVICE}: epoch {epoch}/{EPOCHS}, loss {loss:.4f}"
                        )

                model, src_vocab, tgt_vocab, pairs = train_from_corpus(
                    CORPUS_PATH,
                    epochs=EPOCHS,
                    batch_size=BATCH_SIZE,
                    learning_rate=LEARNING_RATE,
                    max_pairs=MAX_PAIRS,
                    progress_callback=progress,
                )
                save_checkpoint(
                    MODEL_PATH,
                    model,
                    src_vocab,
                    tgt_vocab,
                    metadata={
                        "corpus": str(CORPUS_PATH),
                        "pairs": len(pairs),
                        "epochs": EPOCHS,
                        "batch_size": BATCH_SIZE,
                        "learning_rate": LEARNING_RATE,
                    },
                )
                metadata = {"pairs": len(pairs), "epochs": EPOCHS}
        except Exception as exc:
            self.root.after(0, lambda: self._show_error(f"Setup failed:\n{exc}"))
            return

        def finish() -> None:
            self.model = model
            self.src_vocab = src_vocab
            self.tgt_vocab = tgt_vocab
            detail = f"Ready on {DEVICE}. Model: {MODEL_PATH}"
            if metadata:
                detail += f" | metadata: {metadata}"
            self.status_var.set(detail)
            self._set_ready(True)
            self.translate_current()

        self.root.after(0, finish)

    def _show_error(self, message: str) -> None:
        self.status_var.set(message)
        self._set_output(message)

    def translate_current(self) -> None:
        if self.model is None:
            return

        text = self.input_var.get().strip()
        if not text:
            self._set_output("Please enter an English sentence.")
            return

        try:
            result = translate(self.model, text, self.src_vocab, self.tgt_vocab)
        except Exception as exc:
            self._set_output(str(exc))
            return

        self._set_output(result)


def main() -> None:
    root = tk.Tk()
    TranslatorApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
