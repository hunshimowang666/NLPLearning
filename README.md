# Transformer 架构代码学习

这个小项目用一个可运行的 NumPy 脚本，把 Transformer 的核心结构拆开讲。

## 怎么运行

在 VSCode 终端中运行:

```powershell
python src/learn_transformer.py
```

或者打开 `src/learn_transformer.py`，用 VSCode 的运行按钮启动。

如果想看一个最小翻译训练流程，运行:

```powershell
python src/train_toy_translator.py
```

如果想打开一个简单 GUI 输入句子翻译，运行:

```powershell
python src/toy_translator_gui.py
```

## 你会在代码里看到什么

- token 和 embedding: 文字如何变成向量
- position encoding: 为什么模型需要知道词的位置
- Q / K / V: 注意力机制的三个核心矩阵
- scaled dot-product attention: `softmax(QK^T / sqrt(d_k))V`
- multi-head attention: 多个注意力头并行观察句子
- residual + layer norm: 深层模型为什么更容易训练
- feed-forward network: 对每个 token 的表示继续加工
- decoder mask: GPT 这类模型为什么不能偷看未来 token

## 建议学习方式

1. 先直接运行脚本，看输出分成了哪些模块。
2. 在 `scaled_dot_product_attention` 函数里打断点。
3. 单步调试，观察 `scores`、`weights`、`output` 三个变量。
4. 修改 `sentence = "我 喜欢 学习 NLP"`，看注意力矩阵 shape 如何变化。
5. 修改 `num_heads = 2`，再观察 multi-head 的拆分和合并。

## 一句话理解

Transformer 的核心是:

```text
每个 token 用 Query 去匹配所有 token 的 Key，
得到注意力权重，
再按权重汇总所有 token 的 Value。
```

多层堆叠后，模型就能从词、短语、句法关系一路抽象到语义关系。

## 玩具翻译训练

`src/train_toy_translator.py` 使用 PyTorch 的 `nn.Transformer` 训练一个很小的英文到中文 token 翻译器。

它演示的是完整训练流程:

```text
英文/中文句对
-> 构建词表
-> token 转 id
-> Encoder-Decoder Transformer
-> 交叉熵 loss
-> loss.backward()
-> optimizer.step()
-> 自回归生成译文
```

训练数据很小，所以它只是教学玩具，不是通用翻译器。

GUI 版本会优先使用 Tatoeba 开放语料。如果 `data/tatoeba_eng_cmn.tsv` 不存在，它会先下载并抽取；
如果 `models/tatoeba_eng_cmn_5000.pt` 不存在，它会先训练并保存。之后再次打开会直接加载模型。

## 本地平行语料训练

如果你有合法来源的中英对照语料，可以整理成 TSV:

```text
source sentence<TAB>target sentence
```

然后运行:

```powershell
python src/train_parallel_translator.py --corpus data/sample_parallel_corpus.tsv --epochs 200
```

这个入口适合继续扩大语料。中文可以不加空格，脚本会把中文按字切，英文按词切。

也可以从 OPUS OpenSubtitles 开放语料导出更大的英文到中文句对:

```powershell
python src/prepare_opus_parallel.py --max-pairs 500000
python src/train_parallel_translator.py --corpus data/opus_opensubtitles_en_zh_cn_500k.tsv --epochs 10 --batch-size 64 --save models/opus_opensubtitles_en_zh_cn_500k.pt
```

OPUS OpenSubtitles v2024 的英中压缩包约 594MB，脚本会缓存到 `data/opus_cache`。
GUI 现在默认使用这个 50 万句对配置。
