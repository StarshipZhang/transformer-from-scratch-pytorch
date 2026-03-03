import torch
import torch.nn.functional as F

from transformer import Transformer


def main() -> None:
    """
    简单训练前向测试。

    测试目标：
    1. 验证模型前向传播可以跑通
    2. 验证 loss 可以正常计算
    3. 验证 backward 和 optimizer.step() 可以完成一次参数更新
    """

    torch.manual_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pad_idx = 0

    model = Transformer(
        src_vocab_size=100,
        tgt_vocab_size=120,
        d_model=128,
        num_heads=8,
        num_encoder_layers=2,
        num_decoder_layers=2,
        d_ff=256,
        dropout=0.1,
        max_len=64,
        pad_idx=pad_idx,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # 两个样本的 toy 数据，末尾包含 padding，用来验证 mask 逻辑是否正常。
    src = torch.tensor(
        [
            [1, 5, 9, 4, 2, 0],
            [7, 3, 8, 6, 0, 0],
        ],
        dtype=torch.long,
        device=device,
    )

    tgt = torch.tensor(
        [
            [1, 11, 13, 15, 2, 0],
            [1, 21, 22, 2, 0, 0],
        ],
        dtype=torch.long,
        device=device,
    )

    # 训练时通常采用 teacher forcing：
    # - 输入给解码器的是去掉最后一个 token 的序列
    # - 监督目标是右移一位后的序列
    tgt_input = tgt[:, :-1]
    tgt_output = tgt[:, 1:]

    model.train()
    optimizer.zero_grad()

    logits, attention_info = model(src, tgt_input)

    batch_size, seq_len, vocab_size = logits.shape
    loss = F.cross_entropy(
        logits.reshape(batch_size * seq_len, vocab_size),
        tgt_output.reshape(batch_size * seq_len),
        ignore_index=pad_idx,
    )

    loss.backward()
    optimizer.step()

    print("设备:", device)
    print("logits 形状:", logits.shape)
    print("loss:", float(loss.item()))
    print("编码器层数:", len(attention_info["encoder_self_attention"]))
    print("解码器自注意力层数:", len(attention_info["decoder_self_attention"]))
    print("解码器交叉注意力层数:", len(attention_info["decoder_cross_attention"]))
    print("Transformer 前向传播和一次训练更新均已跑通。")


if __name__ == "__main__":
    main()
