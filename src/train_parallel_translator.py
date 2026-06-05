"""
从本地 TSV 平行语料训练一个小型 Transformer 翻译器。

TSV 格式:
    source sentence<TAB>target sentence

示例:
    i love nlp    我喜欢NLP

运行:
    python src/train_parallel_translator.py --corpus data/sample_parallel_corpus.tsv --epochs 300

说明:
    这个脚本可以读取你自己合法拥有/有授权的双语语料。
    不要把未经授权的整本版权书籍文本放进项目或上传分享。
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
from torch import nn


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

PAD = "<pad>"
BOS = "<bos>"
EOS = "<eos>"
UNK = "<unk>"
DEFAULT_MODEL_CONFIG = {
    "d_model": 128,
    "nhead": 4,
    "num_layers": 2,
    "dim_feedforward": 256,
}


@dataclass
class TrainingProgress:
    epoch: int
    epochs: int
    batch: int
    batches_per_epoch: int
    global_step: int
    total_steps: int
    loss: float
    avg_loss: float
    steps_per_second: float
    elapsed_seconds: float
    eta_seconds: float


TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+|[\u4e00-\u9fff]|[^\s]")
CJK_PATTERN = re.compile(r"^[\u4e00-\u9fff]$")


def tokenize(text: str) -> list[str]:
    """一个极简混合语言 tokenizer: 英文词整体保留，中文按字切。"""
    return TOKEN_PATTERN.findall(text.lower())


def detokenize(tokens: list[str]) -> str:
    pieces: list[str] = []
    for token in tokens:
        if not pieces:
            pieces.append(token)
            continue

        previous = pieces[-1]
        if CJK_PATTERN.match(token) or CJK_PATTERN.match(previous):
            pieces.append(token)
        elif token in {".", ",", "!", "?", ":", ";"}:
            pieces.append(token)
        else:
            pieces.append(" " + token)
    return "".join(pieces)


def load_parallel_corpus(path: Path, max_pairs: int | None = None) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    with path.open("r", encoding="utf-8") as file:
        reader = csv.reader(file, delimiter="\t")
        for line_number, row in enumerate(reader, start=1):
            if not row:
                continue
            if row[0].strip().startswith("#"):
                continue
            parts = row
            if len(parts) != 2:
                raise ValueError(f"第 {line_number} 行不是 TSV 双列格式: {parts}")
            src, tgt = parts[0].strip(), parts[1].strip()
            if src and tgt:
                pairs.append((src, tgt))
            if max_pairs is not None and len(pairs) >= max_pairs:
                break

    if not pairs:
        raise ValueError(f"语料为空: {path}")
    return pairs


def build_vocab(sentences: list[str], min_freq: int = 1, add_bos: bool = False) -> dict[str, int]:
    counts: dict[str, int] = {}
    for sentence in sentences:
        for token in tokenize(sentence):
            counts[token] = counts.get(token, 0) + 1

    special = [PAD, EOS, UNK]
    if add_bos:
        special.insert(1, BOS)

    vocab = {token: index for index, token in enumerate(special)}
    for token in sorted(counts):
        if counts[token] >= min_freq and token not in vocab:
            vocab[token] = len(vocab)
    return vocab


def encode(text: str, vocab: dict[str, int], add_bos: bool = False) -> list[int]:
    ids = []
    if add_bos:
        ids.append(vocab[BOS])
    ids.extend(vocab.get(token, vocab[UNK]) for token in tokenize(text))
    ids.append(vocab[EOS])
    return ids


def pad(rows: list[list[int]], pad_id: int) -> torch.Tensor:
    max_len = max(len(row) for row in rows)
    padded = [row + [pad_id] * (max_len - len(row)) for row in rows]
    return torch.tensor(padded, dtype=torch.long, device=DEVICE)


@dataclass
class Batch:
    src: torch.Tensor
    tgt_in: torch.Tensor
    tgt_out: torch.Tensor


@dataclass
class EncodedPair:
    src: list[int]
    tgt_in: list[int]
    tgt_out: list[int]


def make_batch(
    pairs: list[tuple[str, str]],
    src_vocab: dict[str, int],
    tgt_vocab: dict[str, int],
) -> Batch:
    src_rows = [encode(src, src_vocab) for src, _ in pairs]
    tgt_in_rows = [encode(tgt, tgt_vocab, add_bos=True)[:-1] for _, tgt in pairs]
    tgt_out_rows = [encode(tgt, tgt_vocab, add_bos=False) for _, tgt in pairs]
    return Batch(
        src=pad(src_rows, src_vocab[PAD]),
        tgt_in=pad(tgt_in_rows, tgt_vocab[PAD]),
        tgt_out=pad(tgt_out_rows, tgt_vocab[PAD]),
    )


def iter_batches(
    pairs: list[tuple[str, str]],
    src_vocab: dict[str, int],
    tgt_vocab: dict[str, int],
    batch_size: int,
) -> list[Batch]:
    return [
        make_batch(pairs[index:index + batch_size], src_vocab, tgt_vocab)
        for index in range(0, len(pairs), batch_size)
    ]


def encode_pairs(
    pairs: list[tuple[str, str]],
    src_vocab: dict[str, int],
    tgt_vocab: dict[str, int],
) -> list[EncodedPair]:
    encoded = []
    for src, tgt in pairs:
        encoded.append(
            EncodedPair(
                src=encode(src, src_vocab),
                tgt_in=encode(tgt, tgt_vocab, add_bos=True)[:-1],
                tgt_out=encode(tgt, tgt_vocab, add_bos=False),
            )
        )
    return encoded


def make_encoded_batch(rows: list[EncodedPair], src_pad_id: int, tgt_pad_id: int) -> Batch:
    return Batch(
        src=pad([row.src for row in rows], src_pad_id),
        tgt_in=pad([row.tgt_in for row in rows], tgt_pad_id),
        tgt_out=pad([row.tgt_out for row in rows], tgt_pad_id),
    )


def iter_encoded_batches(
    rows: list[EncodedPair],
    indexes: list[int],
    batch_size: int,
    src_pad_id: int,
    tgt_pad_id: int,
):
    for start in range(0, len(indexes), batch_size):
        batch_indexes = indexes[start:start + batch_size]
        yield make_encoded_batch(
            [rows[index] for index in batch_indexes],
            src_pad_id,
            tgt_pad_id,
        )


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        positions = torch.arange(max_len).unsqueeze(1)
        dims = torch.arange(d_model).unsqueeze(0)
        angle_rates = 1 / torch.pow(10000, (2 * (dims // 2)) / d_model)
        angles = positions * angle_rates

        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(angles[:, 0::2])
        pe[:, 1::2] = torch.cos(angles[:, 1::2])
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.size(1)]


class ParallelTranslator(nn.Module):
    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 256,
    ):
        super().__init__()
        self.d_model = d_model
        self.src_embedding = nn.Embedding(src_vocab_size, d_model)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model)
        self.position = PositionalEncoding(d_model)
        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_layers,
            num_decoder_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=0.1,
            batch_first=True,
        )
        self.output = nn.Linear(d_model, tgt_vocab_size)

    def forward(
        self,
        src: torch.Tensor,
        tgt_in: torch.Tensor,
        src_pad_id: int,
        tgt_pad_id: int,
    ) -> torch.Tensor:
        src_padding_mask = src == src_pad_id
        tgt_padding_mask = tgt_in == tgt_pad_id
        tgt_len = tgt_in.size(1)
        tgt_mask = torch.triu(torch.ones(tgt_len, tgt_len, device=DEVICE), diagonal=1).bool()

        src_x = self.position(self.src_embedding(src) * math.sqrt(self.d_model))
        tgt_x = self.position(self.tgt_embedding(tgt_in) * math.sqrt(self.d_model))
        hidden = self.transformer(
            src=src_x,
            tgt=tgt_x,
            tgt_mask=tgt_mask,
            src_key_padding_mask=src_padding_mask,
            tgt_key_padding_mask=tgt_padding_mask,
            memory_key_padding_mask=src_padding_mask,
        )
        return self.output(hidden)


def train(
    model: ParallelTranslator,
    pairs: list[tuple[str, str]],
    src_vocab: dict[str, int],
    tgt_vocab: dict[str, int],
    epochs: int,
    batch_size: int,
    learning_rate: float,
    progress_callback: Callable[[TrainingProgress], None] | None = None,
    checkpoint_path: Path | None = None,
    completed_epochs: int = 0,
    optimizer_state: dict[str, object] | None = None,
    checkpoint_metadata: dict[str, object] | None = None,
) -> None:
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    if optimizer_state is not None:
        optimizer.load_state_dict(optimizer_state)
    loss_fn = nn.CrossEntropyLoss(ignore_index=tgt_vocab[PAD])
    encoded_pairs = encode_pairs(pairs, src_vocab, tgt_vocab)
    steps_per_epoch = max(1, math.ceil(len(encoded_pairs) / batch_size))
    total_steps = steps_per_epoch * epochs
    started_at = time.perf_counter()
    last_progress_at = started_at
    progress_interval = 2.0

    for epoch in range(completed_epochs + 1, epochs + 1):
        model.train()
        total_loss = 0.0
        permutation = torch.randperm(len(encoded_pairs)).tolist()

        for batch_index, batch in enumerate(iter_encoded_batches(
            encoded_pairs,
            permutation,
            batch_size,
            src_vocab[PAD],
            tgt_vocab[PAD],
        ), start=1):
            logits = model(batch.src, batch.tgt_in, src_vocab[PAD], tgt_vocab[PAD])
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), batch.tgt_out.reshape(-1))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_value = loss.item()
            total_loss += loss_value

            global_step = (epoch - 1) * steps_per_epoch + batch_index
            session_step = global_step - completed_epochs * steps_per_epoch
            now = time.perf_counter()
            is_epoch_end = batch_index == steps_per_epoch
            should_report = progress_callback is not None and (
                is_epoch_end or now - last_progress_at >= progress_interval
            )
            if should_report:
                elapsed = max(now - started_at, 1e-9)
                steps_per_second = session_step / elapsed
                remaining_steps = max(total_steps - global_step, 0)
                eta_seconds = remaining_steps / steps_per_second if steps_per_second else 0.0
                progress_callback(
                    TrainingProgress(
                        epoch=epoch,
                        epochs=epochs,
                        batch=batch_index,
                        batches_per_epoch=steps_per_epoch,
                        global_step=global_step,
                        total_steps=total_steps,
                        loss=loss_value,
                        avg_loss=total_loss / batch_index,
                        steps_per_second=steps_per_second,
                        elapsed_seconds=elapsed,
                        eta_seconds=eta_seconds,
                    )
                )
                last_progress_at = now

        avg_loss = total_loss / steps_per_epoch
        if checkpoint_path is not None:
            save_training_checkpoint(
                checkpoint_path,
                model,
                optimizer,
                src_vocab,
                tgt_vocab,
                completed_epochs=epoch,
                epochs=epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                metadata={
                    **(checkpoint_metadata or {}),
                    "last_loss": avg_loss,
                },
            )
        if epoch == 1 or epoch % 1 == 0:
            print(f"epoch {epoch:>4} | loss {avg_loss:.4f}")


def create_model(
    src_vocab: dict[str, int],
    tgt_vocab: dict[str, int],
    config: dict[str, int] | None = None,
) -> ParallelTranslator:
    config = config or DEFAULT_MODEL_CONFIG
    return ParallelTranslator(
        len(src_vocab),
        len(tgt_vocab),
        d_model=config["d_model"],
        nhead=config["nhead"],
        num_layers=config["num_layers"],
        dim_feedforward=config["dim_feedforward"],
    ).to(DEVICE)


def save_checkpoint(
    path: Path,
    model: ParallelTranslator,
    src_vocab: dict[str, int],
    tgt_vocab: dict[str, int],
    config: dict[str, int] | None = None,
    metadata: dict[str, object] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "src_vocab": src_vocab,
            "tgt_vocab": tgt_vocab,
            "config": config or DEFAULT_MODEL_CONFIG,
            "metadata": metadata or {},
        },
        path,
    )


def save_training_checkpoint(
    path: Path,
    model: ParallelTranslator,
    optimizer: torch.optim.Optimizer,
    src_vocab: dict[str, int],
    tgt_vocab: dict[str, int],
    completed_epochs: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    config: dict[str, int] | None = None,
    metadata: dict[str, object] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "src_vocab": src_vocab,
            "tgt_vocab": tgt_vocab,
            "config": config or DEFAULT_MODEL_CONFIG,
            "completed_epochs": completed_epochs,
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "metadata": metadata or {},
        },
        temp_path,
    )
    temp_path.replace(path)


def load_training_checkpoint(path: Path) -> dict[str, object]:
    return torch.load(path, map_location=DEVICE)


def load_checkpoint(path: Path) -> tuple[ParallelTranslator, dict[str, int], dict[str, int], dict[str, object]]:
    checkpoint = torch.load(path, map_location=DEVICE)
    src_vocab = checkpoint["src_vocab"]
    tgt_vocab = checkpoint["tgt_vocab"]
    config = checkpoint.get("config", DEFAULT_MODEL_CONFIG)
    model = create_model(src_vocab, tgt_vocab, config)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    metadata = checkpoint.get("metadata", {})
    return model, src_vocab, tgt_vocab, metadata


def train_from_corpus(
    corpus: Path,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    max_pairs: int | None = None,
    min_freq: int = 1,
    progress_callback: Callable[[TrainingProgress], None] | None = None,
    resume_checkpoint_path: Path | None = None,
) -> tuple[ParallelTranslator, dict[str, int], dict[str, int], list[tuple[str, str]]]:
    torch.manual_seed(7)
    pairs = load_parallel_corpus(corpus, max_pairs=max_pairs)
    completed_epochs = 0
    optimizer_state = None
    checkpoint_metadata: dict[str, object] = {
        "corpus": str(corpus),
        "pairs": len(pairs),
        "max_pairs": max_pairs,
        "min_freq": min_freq,
    }

    if resume_checkpoint_path is not None and resume_checkpoint_path.exists():
        checkpoint = load_training_checkpoint(resume_checkpoint_path)
        src_vocab = checkpoint["src_vocab"]
        tgt_vocab = checkpoint["tgt_vocab"]
        config = checkpoint.get("config", DEFAULT_MODEL_CONFIG)
        model = create_model(src_vocab, tgt_vocab, config)
        model.load_state_dict(checkpoint["model_state"])
        optimizer_state = checkpoint.get("optimizer_state")
        completed_epochs = int(checkpoint.get("completed_epochs", 0))
        saved_batch_size = int(checkpoint.get("batch_size", batch_size))
        saved_lr = float(checkpoint.get("learning_rate", learning_rate))
        if saved_batch_size != batch_size:
            raise ValueError(
                f"resume checkpoint batch_size is {saved_batch_size}, but current batch_size is {batch_size}"
            )
        if saved_lr != learning_rate:
            raise ValueError(
                f"resume checkpoint learning_rate is {saved_lr}, but current learning_rate is {learning_rate}"
            )
        checkpoint_metadata.update(checkpoint.get("metadata", {}))
        if completed_epochs >= epochs:
            model.eval()
            return model, src_vocab, tgt_vocab, pairs
    else:
        src_vocab = build_vocab([src for src, _ in pairs], min_freq=min_freq)
        tgt_vocab = build_vocab([tgt for _, tgt in pairs], min_freq=min_freq, add_bos=True)
        model = create_model(src_vocab, tgt_vocab)

    train(
        model,
        pairs,
        src_vocab,
        tgt_vocab,
        epochs,
        batch_size,
        learning_rate,
        progress_callback,
        checkpoint_path=resume_checkpoint_path,
        completed_epochs=completed_epochs,
        optimizer_state=optimizer_state,
        checkpoint_metadata=checkpoint_metadata,
    )
    return model, src_vocab, tgt_vocab, pairs


@torch.no_grad()
def translate(
    model: ParallelTranslator,
    text: str,
    src_vocab: dict[str, int],
    tgt_vocab: dict[str, int],
    max_len: int = 80,
) -> str:
    model.eval()
    id_to_tgt = {index: token for token, index in tgt_vocab.items()}
    src = torch.tensor([encode(text, src_vocab)], dtype=torch.long, device=DEVICE)

    generated = [tgt_vocab[BOS]]
    for _ in range(max_len):
        tgt_in = torch.tensor([generated], dtype=torch.long, device=DEVICE)
        logits = model(src, tgt_in, src_vocab[PAD], tgt_vocab[PAD])
        next_id = int(logits[0, -1].argmax())
        if next_id == tgt_vocab[EOS]:
            break
        generated.append(next_id)

    tokens = [
        id_to_tgt[token_id]
        for token_id in generated[1:]
        if id_to_tgt[token_id] not in {PAD, BOS, EOS}
    ]
    return detokenize(tokens)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, default=Path("data/sample_parallel_corpus.tsv"))
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--max-pairs", type=int, default=None)
    parser.add_argument("--min-freq", type=int, default=1)
    parser.add_argument("--save", type=Path, default=None)
    parser.add_argument("--resume-checkpoint", type=Path, default=None)
    args = parser.parse_args()

    print("device:", DEVICE)
    model, src_vocab, tgt_vocab, pairs = train_from_corpus(
        args.corpus,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        max_pairs=args.max_pairs,
        min_freq=args.min_freq,
        resume_checkpoint_path=args.resume_checkpoint,
    )
    print("pairs:", len(pairs))
    print("src vocab size:", len(src_vocab))
    print("tgt vocab size:", len(tgt_vocab))

    if args.save is not None:
        save_checkpoint(
            args.save,
            model,
            src_vocab,
            tgt_vocab,
            metadata={
                "corpus": str(args.corpus),
                "pairs": len(pairs),
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "learning_rate": args.lr,
                "min_freq": args.min_freq,
            },
        )
        print(f"saved model: {args.save}")

    print("\n训练集样例翻译:")
    for src, tgt in pairs[:5]:
        print(f"{src} -> {translate(model, src, src_vocab, tgt_vocab)}  | expected: {tgt}")

    if not sys.stdin.isatty():
        return

    print("\n输入源语言句子试译，空行退出。")
    while True:
        try:
            text = input("> ").strip()
        except EOFError:
            break
        if not text:
            break
        print(translate(model, text, src_vocab, tgt_vocab))


if __name__ == "__main__":
    main()
