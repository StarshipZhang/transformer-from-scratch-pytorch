# PyTorch Transformer 从零实现

本项目在 `PyTorch` 上从零实现了一个完整的 `Transformer` 编码器-解码器架构，包含多头注意力、前馈网络、层归一化、位置编码、Encoder、Decoder，以及一个可直接运行的测试脚本。

## 项目结构

```text
transformer-impl/
├── README.md
├── test.py
└── transformer/
    ├── __init__.py
    ├── layers.py
    └── model.py
```

## 主要内容

- `transformer/layers.py`
  - `LayerNorm`
  - `PositionalEncoding`
  - `TokenEmbedding`
  - `MultiHeadAttention`
  - `PositionwiseFeedForward`
  - `EncoderLayer`
  - `DecoderLayer`
- `transformer/model.py`
  - `create_padding_mask`
  - `create_subsequent_mask`
  - `Encoder`
  - `Decoder`
  - `Transformer`
- `test.py`
  - 构造一组简单的 toy 数据
  - 执行一次完整前向传播
  - 计算交叉熵损失并执行一次反向传播与参数更新

## 运行方法

先安装 PyTorch：

```bash
pip install torch
```

然后在项目根目录运行：

```bash
python test.py
```

如果运行成功，你会看到模型输出张量形状、loss 数值，以及“前向传播和一次训练更新均已跑通”的提示。
