"""
用代码拆开 Transformer。

运行:
    python src/learn_transformer.py

这个文件不是为了训练一个强大的模型，而是为了让你在 VSCode 里
逐行看清楚 Transformer 的关键零件:
token -> embedding -> Q/K/V -> self-attention -> multi-head -> FFN。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


np.set_printoptions(precision=3, suppress=True)


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0, x)


def layer_norm(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps)


def positional_encoding(seq_len: int, d_model: int) -> np.ndarray:
    """经典正弦位置编码: 给每个位置一个可区分的向量。"""
    positions = np.arange(seq_len)[:, None]
    dims = np.arange(d_model)[None, :]
    angle_rates = 1 / np.power(10000, (2 * (dims // 2)) / d_model)
    angles = positions * angle_rates

    pe = np.zeros((seq_len, d_model))
    pe[:, 0::2] = np.sin(angles[:, 0::2])
    pe[:, 1::2] = np.cos(angles[:, 1::2])
    return pe


def scaled_dot_product_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    mask_future: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V

    q/k/v shape:
        单头: (seq_len, d_k)
        多头: (num_heads, seq_len, d_k)
    """
    d_k = q.shape[-1]
    scores = q @ np.swapaxes(k, -1, -2) / math.sqrt(d_k)

    if mask_future:
        seq_len = scores.shape[-1]
        future_mask = np.triu(np.ones((seq_len, seq_len)), k=1).astype(bool)
        scores = np.where(future_mask, -1e9, scores)

    weights = softmax(scores, axis=-1)
    output = weights @ v
    return output, weights, scores


@dataclass
class TinyTransformerWeights:
    token_embedding: np.ndarray
    w_q: np.ndarray
    w_k: np.ndarray
    w_v: np.ndarray
    w_o: np.ndarray
    ffn_w1: np.ndarray
    ffn_b1: np.ndarray
    ffn_w2: np.ndarray
    ffn_b2: np.ndarray


def build_tiny_weights(vocab_size: int, d_model: int, d_ff: int) -> TinyTransformerWeights:
    rng = np.random.default_rng(7)
    scale = 0.35
    return TinyTransformerWeights(
        token_embedding=rng.normal(0, scale, size=(vocab_size, d_model)),
        w_q=rng.normal(0, scale, size=(d_model, d_model)),
        w_k=rng.normal(0, scale, size=(d_model, d_model)),
        w_v=rng.normal(0, scale, size=(d_model, d_model)),
        w_o=rng.normal(0, scale, size=(d_model, d_model)),
        ffn_w1=rng.normal(0, scale, size=(d_model, d_ff)),
        ffn_b1=np.zeros(d_ff),
        ffn_w2=rng.normal(0, scale, size=(d_ff, d_model)),
        ffn_b2=np.zeros(d_model),
    )


def split_heads(x: np.ndarray, num_heads: int) -> np.ndarray:
    seq_len, d_model = x.shape
    d_head = d_model // num_heads
    return x.reshape(seq_len, num_heads, d_head).transpose(1, 0, 2)


def combine_heads(x: np.ndarray) -> np.ndarray:
    num_heads, seq_len, d_head = x.shape
    return x.transpose(1, 0, 2).reshape(seq_len, num_heads * d_head)


def print_block(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def print_matrix(name: str, value: np.ndarray) -> None:
    print(f"\n{name} shape={value.shape}")
    print(value)


def explain_encoder_layer(
    x: np.ndarray,
    weights: TinyTransformerWeights,
    num_heads: int,
) -> tuple[np.ndarray, np.ndarray]:
    print_block("4. 一个 Encoder Layer = Multi-Head Attention + 残差归一化 + FFN")

    q = x @ weights.w_q
    k = x @ weights.w_k
    v = x @ weights.w_v

    q_heads = split_heads(q, num_heads)
    k_heads = split_heads(k, num_heads)
    v_heads = split_heads(v, num_heads)

    head_output, attention_weights, _ = scaled_dot_product_attention(q_heads, k_heads, v_heads)
    multi_head_output = combine_heads(head_output) @ weights.w_o

    print_matrix("第 0 个 head 的注意力权重", attention_weights[0])
    print_matrix("第 1 个 head 的注意力权重", attention_weights[1])

    after_attention = layer_norm(x + multi_head_output)
    print_matrix("残差 + LayerNorm 之后", after_attention)

    ffn_hidden = relu(after_attention @ weights.ffn_w1 + weights.ffn_b1)
    ffn_output = ffn_hidden @ weights.ffn_w2 + weights.ffn_b2
    encoder_output = layer_norm(after_attention + ffn_output)

    print_matrix("FFN 隐藏层: 对每个 token 单独加工", ffn_hidden)
    print_matrix("Encoder layer 最终输出", encoder_output)
    return encoder_output, attention_weights


def demo_decoder_mask(x: np.ndarray, weights: TinyTransformerWeights) -> None:
    print_block("5. Decoder 的 Masked Self-Attention: 生成时不能偷看未来")

    q = x @ weights.w_q
    k = x @ weights.w_k
    v = x @ weights.w_v
    _, weights_without_mask, _ = scaled_dot_product_attention(q, k, v, mask_future=False)
    _, weights_with_mask, _ = scaled_dot_product_attention(q, k, v, mask_future=True)

    print_matrix("不加 mask: 每个位置都能看见所有 token", weights_without_mask)
    print_matrix("加 mask: 第 i 行只能看见自己和左边 token", weights_with_mask)


def main() -> None:
    sentence = "我 喜欢 学习 NLP"
    tokens = sentence.split()
    vocab = {token: index for index, token in enumerate(tokens)}
    token_ids = np.array([vocab[token] for token in tokens])

    d_model = 8
    d_ff = 16
    num_heads = 2
    weights = build_tiny_weights(vocab_size=len(vocab), d_model=d_model, d_ff=d_ff)

    print_block("1. Token 和 Embedding: 把文字变成向量")
    print("tokens:", tokens)
    print("token_ids:", token_ids)

    token_vectors = weights.token_embedding[token_ids]
    print_matrix("词向量 token_vectors", token_vectors)

    print_block("2. Position Encoding: Self-Attention 本身不知道顺序")
    positions = positional_encoding(seq_len=len(tokens), d_model=d_model)
    x = token_vectors + positions
    print_matrix("位置编码 positions", positions)
    print_matrix("Transformer 输入 x = 词向量 + 位置编码", x)

    print_block("3. 单头 Self-Attention: Q 找 K, 再取走 V")
    q = x @ weights.w_q
    k = x @ weights.w_k
    v = x @ weights.w_v
    attention_output, attention_weights, attention_scores = scaled_dot_product_attention(q, k, v)

    print_matrix("Q: Query, 当前 token 想找什么", q)
    print_matrix("K: Key, 每个 token 提供什么匹配线索", k)
    print_matrix("V: Value, 真正被加权汇总的信息", v)
    print_matrix("QK^T / sqrt(d_k): 原始相关性分数", attention_scores)
    print_matrix("softmax 后的注意力权重: 每一行加起来都是 1", attention_weights)
    print_matrix("Attention 输出: 每个 token 融合上下文后的新表示", attention_output)

    encoder_output, _ = explain_encoder_layer(x, weights, num_heads=num_heads)
    demo_decoder_mask(x, weights)

    print_block("6. 你现在应该抓住的主线")
    print("Transformer 不按顺序一个词一个词读。")
    print("它让每个 token 用 Q 去匹配所有 token 的 K，得到注意力权重。")
    print("然后用这些权重汇总所有 token 的 V。")
    print("Multi-Head = 并行做多组注意力，从多个角度看句子。")
    print("Encoder 适合理解文本；Decoder 加 mask 后适合从左到右生成文本。")
    print()
    print("最终 encoder_output 的 shape:", encoder_output.shape)


if __name__ == "__main__":
    main()
