import copy

import torch
from torch import nn

from .layers import DecoderLayer, EncoderLayer, PositionalEncoding, TokenEmbedding


def create_padding_mask(tokens: torch.Tensor, pad_idx: int = 0) -> torch.Tensor:
    """
    生成 padding mask。

    返回形状：
    - [batch_size, 1, 1, seq_len]

    语义：
    - True  表示当前位置是有效 token，可以被关注
    - False 表示当前位置是 padding，需要被屏蔽
    """

    return (tokens != pad_idx).unsqueeze(1).unsqueeze(2)


def create_subsequent_mask(size: int, device: torch.device | None = None) -> torch.Tensor:
    """
    生成下三角因果掩码，防止解码器看到未来时刻的信息。

    返回形状：
    - [1, 1, size, size]
    """

    mask = torch.tril(torch.ones(size, size, dtype=torch.bool, device=device))
    return mask.unsqueeze(0).unsqueeze(1)


class Encoder(nn.Module):
    """
    完整编码器，由多个 EncoderLayer 堆叠而成。
    """

    def __init__(
        self,
        num_layers: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        layer = EncoderLayer(d_model, num_heads, d_ff, dropout)
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(num_layers)])

    def forward(
        self,
        x: torch.Tensor,
        src_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        attention_maps = []
        for layer in self.layers:
            x, attn_weights = layer(x, src_mask)
            attention_maps.append(attn_weights)
        return x, attention_maps


class Decoder(nn.Module):
    """
    完整解码器，由多个 DecoderLayer 堆叠而成。
    """

    def __init__(
        self,
        num_layers: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        layer = DecoderLayer(d_model, num_heads, d_ff, dropout)
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(num_layers)])

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: torch.Tensor | None = None,
        memory_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        self_attention_maps = []
        cross_attention_maps = []

        for layer in self.layers:
            x, self_attn_weights, cross_attn_weights = layer(x, memory, tgt_mask, memory_mask)
            self_attention_maps.append(self_attn_weights)
            cross_attention_maps.append(cross_attn_weights)

        return x, self_attention_maps, cross_attention_maps


class Transformer(nn.Module):
    """
    从零实现的标准 Encoder-Decoder Transformer。

    包含：
    - 源端 / 目标端词嵌入
    - 正弦位置编码
    - Encoder
    - Decoder
    - 输出投影层
    """

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 512,
        num_heads: int = 8,
        num_encoder_layers: int = 6,
        num_decoder_layers: int = 6,
        d_ff: int = 2048,
        dropout: float = 0.1,
        max_len: int = 5000,
        pad_idx: int = 0,
    ) -> None:
        super().__init__()
        self.pad_idx = pad_idx

        self.src_embedding = TokenEmbedding(src_vocab_size, d_model)
        self.tgt_embedding = TokenEmbedding(tgt_vocab_size, d_model)
        self.position_encoding = PositionalEncoding(d_model, max_len)
        self.embedding_dropout = nn.Dropout(dropout)

        self.encoder = Encoder(num_encoder_layers, d_model, num_heads, d_ff, dropout)
        self.decoder = Decoder(num_decoder_layers, d_model, num_heads, d_ff, dropout)

        self.generator = nn.Linear(d_model, tgt_vocab_size)

    def encode(
        self,
        src_tokens: torch.Tensor,
        src_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        if src_mask is None:
            src_mask = create_padding_mask(src_tokens, self.pad_idx)

        src_embeddings = self.src_embedding(src_tokens)
        src_embeddings = self.position_encoding(src_embeddings)
        src_embeddings = self.embedding_dropout(src_embeddings)
        return self.encoder(src_embeddings, src_mask)

    def decode(
        self,
        tgt_tokens: torch.Tensor,
        memory: torch.Tensor,
        src_mask: torch.Tensor | None = None,
        tgt_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        if src_mask is None:
            raise ValueError("decode 阶段需要提供 src_mask，以便交叉注意力屏蔽源端 padding。")

        if tgt_mask is None:
            tgt_padding_mask = create_padding_mask(tgt_tokens, self.pad_idx)
            causal_mask = create_subsequent_mask(tgt_tokens.size(1), tgt_tokens.device)
            tgt_mask = tgt_padding_mask & causal_mask

        tgt_embeddings = self.tgt_embedding(tgt_tokens)
        tgt_embeddings = self.position_encoding(tgt_embeddings)
        tgt_embeddings = self.embedding_dropout(tgt_embeddings)
        return self.decoder(tgt_embeddings, memory, tgt_mask, src_mask)

    def forward(
        self,
        src_tokens: torch.Tensor,
        tgt_tokens: torch.Tensor,
        src_mask: torch.Tensor | None = None,
        tgt_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, list[torch.Tensor]]]:
        if src_mask is None:
            src_mask = create_padding_mask(src_tokens, self.pad_idx)

        memory, encoder_attention_maps = self.encode(src_tokens, src_mask)
        decoder_output, decoder_self_attention_maps, decoder_cross_attention_maps = self.decode(
            tgt_tokens=tgt_tokens,
            memory=memory,
            src_mask=src_mask,
            tgt_mask=tgt_mask,
        )

        logits = self.generator(decoder_output)
        attention_info = {
            "encoder_self_attention": encoder_attention_maps,
            "decoder_self_attention": decoder_self_attention_maps,
            "decoder_cross_attention": decoder_cross_attention_maps,
        }
        return logits, attention_info
