# NLPLearning 学习记录

## 当前目标

用代码真正理解 Transformer 架构，而不是只背概念。

## 已完成

- 在 `src/learn_transformer.py` 中写了一个纯 Python + NumPy 的 Transformer 拆解脚本。
- 在 `src/train_toy_translator.py` 中写了一个 PyTorch 玩具翻译训练脚本。
- 在 `src/train_parallel_translator.py` 中写了一个读取本地 TSV 平行语料的训练脚本。
- 在 `src/prepare_tatoeba_parallel.py` 中写了一个下载并抽取 Tatoeba 开放平行语料的脚本。
- 在 `src/prepare_opus_parallel.py` 中写了一个下载并抽取 OPUS OpenSubtitles 50 万句对的脚本。
- 脚本已经在 `D:\LJZCodings\NLPLearning` 中验证可以运行。
- C 盘旧副本 `C:\Users\Administrator\Documents\NLPLearning` 已清理。

## 当前代码讲了什么

`src/learn_transformer.py` 按下面顺序拆解 Transformer:

1. token 和 embedding: 文字如何变成向量
2. position encoding: 为什么需要位置信息
3. Q / K / V: self-attention 的三个核心矩阵
4. scaled dot-product attention: `softmax(QK^T / sqrt(d_k))V`
5. multi-head attention: 多个注意力头并行观察句子
6. residual + layer norm: 残差连接和归一化
7. feed-forward network: 对每个 token 的表示继续加工
8. decoder mask: GPT 类模型为什么不能偷看未来 token

## 推荐下一步

1. 在 `scaled_dot_product_attention()` 里打断点。
2. 单步观察 `scores`、`weights`、`output`。
3. 修改 `sentence = "我 喜欢 学习 NLP"`，观察矩阵 shape 如何变化。
4. 把当前 NumPy 版本改写成 PyTorch 版本。
5. 再做一个极小文本分类任务，用 encoder 思路训练起来。

## 玩具翻译器

`src/train_toy_translator.py` 用 40 条英文到中文 token 的小句对训练一个 Encoder-Decoder Transformer。
它演示了:

- 构建源语言和目标语言词表
- 把句子转成 token id
- Decoder 使用 `<bos>` 做 teacher forcing
- 用交叉熵 loss 训练下一个 token
- 用 `loss.backward()` 和 `optimizer.step()` 更新参数
- 推理时从 `<bos>` 开始自回归生成译文

`src/train_parallel_translator.py` 可以读取本地合法平行语料:

```text
source sentence<TAB>target sentence
```

它比玩具词表版本更适合继续扩大数据量，但仍然是学习用小模型，不是生产级翻译系统。

`src/prepare_tatoeba_parallel.py` 默认从 Tatoeba 官方 weekly export 抽取 `eng -> cmn` 句对，
输出 `data/tatoeba_eng_cmn.tsv`，可以作为更大的训练语料。

`src/prepare_opus_parallel.py` 默认从 OPUS OpenSubtitles v2024 抽取 `en -> zh_CN`，
输出 `data/opus_opensubtitles_en_zh_cn_500k.tsv`。GUI 现在默认使用这个 50 万句对配置。

## 重要说明

Codex 对话本身保存在当前 Codex 线程中，不是磁盘文件，不能像代码文件一样完整移动到项目目录。
这个文件是当前对话和学习进度的可移植摘要，方便以后在新环境里继续学习。
