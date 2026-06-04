"""
训练一个非常小的 Transformer 翻译器。

运行:
    python src/train_toy_translator.py

目标不是做真正可用的翻译软件，而是把训练流程走通:
数据 -> token id -> Transformer -> loss -> 反向传播 -> 参数更新 -> 推理生成。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

PAD = "<pad>"
BOS = "<bos>"
EOS = "<eos>"
EN_TO_ZH = "en_to_zh"
ZH_TO_EN = "zh_to_en"


def build_train_pairs() -> list[tuple[str, str]]:
    subjects = {
        "i": "我",
        "you": "你",
        "she": "她",
        "we": "我们",
        "they": "他们",
    }
    objects = {
        "nlp": "NLP",
        "machine learning": "机器学习",
        "deep learning": "深度学习",
        "ai": "AI",
    }

    pairs = []
    for en_subject, zh_subject in subjects.items():
        love = "loves" if en_subject == "she" else "love"
        study = "studies" if en_subject == "she" else "study"
        for en_object, zh_object in objects.items():
            pairs.append((f"{en_subject} {love} {en_object}", f"{zh_subject} 喜欢 {zh_object}"))
            pairs.append((f"{en_subject} {study} {en_object}", f"{zh_subject} 学习 {zh_object}"))
    return pairs


TRAIN_PAIRS = build_train_pairs()


def pairs_for_direction(direction: str) -> list[tuple[str, str]]:
    if direction == EN_TO_ZH:
        return TRAIN_PAIRS
    if direction == ZH_TO_EN:
        return [(zh, en) for en, zh in TRAIN_PAIRS]
    raise ValueError(f"unknown translation direction: {direction}")


def tokenize(text: str) -> list[str]:
    return text.split()


def build_vocab(sentences: list[str], add_bos: bool = False) -> dict[str, int]:
    tokens = {PAD, EOS}
    if add_bos:
        tokens.add(BOS)
    for sentence in sentences:
        tokens.update(tokenize(sentence))
    return {token: index for index, token in enumerate(sorted(tokens))}


@dataclass
class Batch:
    src: torch.Tensor
    tgt_in: torch.Tensor
    tgt_out: torch.Tensor


def encode(tokens: list[str], vocab: dict[str, int], add_bos: bool = False) -> list[int]:
    result = []
    if add_bos:
        result.append(vocab[BOS])
    result.extend(vocab[token] for token in tokens)
    result.append(vocab[EOS])
    return result


def pad(rows: list[list[int]], pad_id: int) -> torch.Tensor:
    max_len = max(len(row) for row in rows)
    padded = [row + [pad_id] * (max_len - len(row)) for row in rows]
    return torch.tensor(padded, dtype=torch.long, device=DEVICE)


def make_batch(
    pairs: list[tuple[str, str]],
    src_vocab: dict[str, int],
    tgt_vocab: dict[str, int],
) -> Batch:
    src_rows = [encode(tokenize(src), src_vocab) for src, _ in pairs]

    # Teacher forcing:
    # decoder 输入: <bos> 我 喜欢 NLP
    # decoder 目标: 我 喜欢 NLP <eos>
    tgt_in_rows = []
    tgt_out_rows = []
    for _, tgt in pairs:
        tgt_tokens = tokenize(tgt)
        tgt_in_rows.append(encode(tgt_tokens, tgt_vocab, add_bos=True)[:-1])
        tgt_out_rows.append(encode(tgt_tokens, tgt_vocab, add_bos=False))

    return Batch(
        src=pad(src_rows, src_vocab[PAD]),
        tgt_in=pad(tgt_in_rows, tgt_vocab[PAD]),
        tgt_out=pad(tgt_out_rows, tgt_vocab[PAD]),
    )


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 100):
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
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len]


class ToyTranslator(nn.Module):
    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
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
            dropout=0.0,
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
    model: ToyTranslator,
    batch: Batch,
    src_vocab: dict[str, int],
    tgt_vocab: dict[str, int],
    epochs: int = 700,
    verbose: bool = True,
) -> None:
    loss_fn = nn.CrossEntropyLoss(ignore_index=tgt_vocab[PAD])
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)

    model.train()
    for epoch in range(1, epochs + 1):
        logits = model(batch.src, batch.tgt_in, src_vocab[PAD], tgt_vocab[PAD])

        # logits:  (batch, tgt_len, vocab)
        # target:  (batch, tgt_len)
        loss = loss_fn(logits.reshape(-1, logits.size(-1)), batch.tgt_out.reshape(-1))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if verbose and (epoch == 1 or epoch % 100 == 0):
            print(f"epoch {epoch:>3} | loss {loss.item():.4f}")


@torch.no_grad()
def translate(
    model: ToyTranslator,
    text: str,
    src_vocab: dict[str, int],
    tgt_vocab: dict[str, int],
    max_len: int = 8,
) -> str:
    model.eval()
    id_to_tgt = {index: token for token, index in tgt_vocab.items()}
    unknown_tokens = [token for token in tokenize(text) if token not in src_vocab]
    if unknown_tokens:
        known_words = sorted(
            token for token in src_vocab
            if token not in {PAD, EOS}
        )
        raise ValueError(
            f"训练语料里没有这些词: {', '.join(unknown_tokens)}\n"
            f"当前可用输入词: {' '.join(known_words)}"
        )

    src_ids = encode(tokenize(text), src_vocab)
    src = torch.tensor([src_ids], dtype=torch.long, device=DEVICE)

    generated = [tgt_vocab[BOS]]
    for _ in range(max_len):
        tgt_in = torch.tensor([generated], dtype=torch.long, device=DEVICE)
        logits = model(src, tgt_in, src_vocab[PAD], tgt_vocab[PAD])
        next_id = int(logits[0, -1].argmax())
        if next_id == tgt_vocab[EOS]:
            break
        generated.append(next_id)

    tokens = [id_to_tgt[token_id] for token_id in generated[1:]]
    return " ".join(tokens)


def create_trained_model(
    epochs: int = 700,
    verbose: bool = True,
    direction: str = EN_TO_ZH,
) -> tuple[ToyTranslator, dict[str, int], dict[str, int]]:
    torch.manual_seed(7)
    pairs = pairs_for_direction(direction)
    src_sentences = [src for src, _ in pairs]
    tgt_sentences = [tgt for _, tgt in pairs]
    src_vocab = build_vocab(src_sentences)
    tgt_vocab = build_vocab(tgt_sentences, add_bos=True)
    batch = make_batch(pairs, src_vocab, tgt_vocab)

    model = ToyTranslator(len(src_vocab), len(tgt_vocab)).to(DEVICE)
    train(model, batch, src_vocab, tgt_vocab, epochs=epochs, verbose=verbose)
    return model, src_vocab, tgt_vocab


def run_demo(direction: str, examples: list[str]) -> None:
    pairs = pairs_for_direction(direction)
    src_sentences = [src for src, _ in pairs]
    tgt_sentences = [tgt for _, tgt in pairs]
    src_vocab = build_vocab(src_sentences)
    tgt_vocab = build_vocab(tgt_sentences, add_bos=True)
    batch = make_batch(pairs, src_vocab, tgt_vocab)

    print(f"\n方向: {direction}")
    print("source vocab:", src_vocab)
    print("target vocab:", tgt_vocab)
    print("src batch shape:", tuple(batch.src.shape))
    print("tgt input shape:", tuple(batch.tgt_in.shape))
    print("tgt output shape:", tuple(batch.tgt_out.shape))

    torch.manual_seed(7)
    model = ToyTranslator(len(src_vocab), len(tgt_vocab)).to(DEVICE)
    train(model, batch, src_vocab, tgt_vocab)

    print("\n训练集内测试:")
    for src, expected in pairs[:5]:
        result = translate(model, src, src_vocab, tgt_vocab)
        print(f"{src:<28} -> {result:<18} expected: {expected}")

    print("\n你可以修改这里试试训练集中出现过的组合:")
    for src in examples:
        print(f"{src:<28} -> {translate(model, src, src_vocab, tgt_vocab)}")


def main() -> None:
    print("device:", DEVICE)

    run_demo(
        EN_TO_ZH,
        ["i love ai", "you study nlp", "we love deep learning", "she studies machine learning"],
    )
    run_demo(
        ZH_TO_EN,
        ["我 喜欢 AI", "你 学习 NLP", "我们 喜欢 深度学习", "她 学习 机器学习"],
    )


if __name__ == "__main__":
    main()
