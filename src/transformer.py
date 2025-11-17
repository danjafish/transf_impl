import math

import torch
from torch import nn
from layers import EncoderLayer, DecoderLayer


class PositionalEncoding(nn.Module):
    """Vanilla 1D sinusoidal positional encoding (Vaswani et al., 2017).

    This module precomputes a [max_len, embed_dim] table of fixed sine–cosine
    positional embeddings and exposes `get(...)` to retrieve a slice. It
    returns **only** the positional encodings; callers add them to token
    embeddings externally (typically after scaling embeddings by sqrt(D)).

    Attributes:
        embed_dim (int): Even embedding width D (2i, 2i+1 channels are sin/cos).
        max_len (int): Maximum supported sequence length.
        base (float): Frequency base (default 10000.0).
        pe (Tensor): Registered buffer of shape [max_len, embed_dim].

    Notes:
        Encoding definition:
            PE[pos, 2i]   = sin(pos / base^(2i / D))
            PE[pos, 2i+1] = cos(pos / base^(2i / D))
        This module does not handle padding or addition to embeddings.
    """

    def __init__(self, embed_dim, max_len=300):
        """Initialize the positional encoding table.

        Args:
            embed_dim (int): Even embedding width D for the sine/cosine pairs.
            max_len (int, optional): Maximum sequence length to precompute. Defaults to 300.
        """
        super().__init__()
        self.embed_dim = embed_dim
        self.max_len = max_len
        self.base = 10000.0
        self.register_buffer("pe", tensor=self.precompute_buffer())

    def precompute_buffer(self) -> torch.Tensor:
        """Build the fixed sinusoidal table.

        Returns:
            torch.Tensor: Positional encodings of shape [max_len, embed_dim].
                Channel 2i uses sine; channel 2i+1 uses cosine with frequencies
                defined by the geometric schedule base^(2i / D).

        Notes:
            The returned tensor is typically float32 on CPU; it is registered as a
            buffer in `__init__` and will move with the module to the active device.
        """
        pe = torch.zeros(size=(self.max_len, self.embed_dim))
        for pos in range(self.max_len):
            for ind in range(self.embed_dim // 2):
                pe[pos, 2 * ind] = math.sin(
                    pos / self.base ** (2 * ind / self.embed_dim)
                )
                pe[pos, 2 * ind + 1] = math.cos(
                    pos / self.base ** (2 * ind / self.embed_dim)
                )
        return pe

    def get(self, seq_len, start_pos=0, device=None, dtype=None):
        """Return a slice of the positional encoding table.

        Args:
            seq_len (int): Number of positions to return.
            start_pos (int, optional): Index of the first position (useful for
                incremental decoding with a KV cache). Defaults to 0.
            device (torch.device | str | None, optional): Target device for the
                returned tensor. If None, uses the buffer's device.
            dtype (torch.dtype | None, optional): Target dtype for the returned
                tensor. If None, uses the buffer's dtype.

        Returns:
            torch.Tensor: Positional encodings of shape [seq_len, embed_dim].

        Notes:
            This method does not add the encodings to token embeddings; callers
            typically do:
                x = x * sqrt(embed_dim) + pe.get(S, device=x.device, dtype=x.dtype)
        """
        assert (start_pos + seq_len) <= self.max_len, (
            f"Requested seq_len {seq_len} "
            f"should be smaller than supported max len {self.max_len}"
        )
        return self.pe[start_pos : start_pos + seq_len].to(device=device, dtype=dtype)


class Encoder(nn.Module):
    def __init__(self, n_layers, input_dim,
                 feature_dim, attn_dropout_p=0.0, ffn_dropout=0.0, n_heads=4):
        super().__init__()
        self.n_layers = n_layers
        self.encoder_list = nn.ModuleList(
            [EncoderLayer(input_dim, feature_dim, attn_dropout_p, ffn_dropout, n_heads) for _ in range(self.n_layers)]
        )

    def forward(self, x, attn_mask=None):
        for l in self.encoder_list:
            x = l(x, attn_mask)
        return x


class Decoder(nn.Module):
    def __init__(self, n_layers, input_dim,
                 feature_dim, attn_dropout_p=0.0, ffn_dropout=0.0, n_heads=4):
        super().__init__()
        self.n_layers = n_layers
        self.decoder_list = nn.ModuleList(
            [DecoderLayer(input_dim, feature_dim, attn_dropout_p, ffn_dropout, n_heads) for _ in range(self.n_layers)]
        )

    def forward(self,  input, data, attn_mask=None):
        x = input
        for l in self.decoder_list:
            x = l(x, data, attn_mask)
        return x


class Transformer(nn.Module):
    def __init__(self, emb_dim, feature_dim, n_encoders, n_decoders, attn_dropout, ffn_dropout, n_heads, max_len):
        super().__init__()

        self.encoder = Encoder(
            n_layers=n_encoders,
            input_dim=emb_dim,
            feature_dim=feature_dim,
            attn_dropout_p=attn_dropout,
            ffn_dropout=ffn_dropout,
            n_heads=n_heads
        )

        self.decoder = Decoder(
            n_layers=n_decoders,
            input_dim=emb_dim,
            feature_dim=feature_dim,
            attn_dropout_p=attn_dropout,
            ffn_dropout=ffn_dropout,
            n_heads=n_heads
        )

        self.PE = PositionalEncoding(
            embed_dim=emb_dim,
            max_len=max_len

        )

    def encode(self, x, encoder_mask=None):
        # encode input sequence x, size B,S,emb_dim
        # already after embedding layer and pos encoder
        # run Encoder, return memory
        pass

    def decode_step(self, x, memory, sa_mask=None, ca_mask=None):
        # x: at step t of decoding - already decoded tokens 0...t-1: B,t,emb_dim
        # memory - B, S, emb_dim - encoder output.
        # sa_mask - self attention mask
        # ca_mask - cross attention mask
        # run decoding for step t
        # based on last hidden layer output (B, T-1, D), make an MLP prediction
        # return logits
        # return: B, 1, vocab_tgt
        # TODO: cashed K and V
        pass

    def generate(self, logits, strategy='default'):
        # get B, S, logits, return sequence, use strategy to decide how it will be generated
        pass

    def forward(self, tokens):
        # input tokens - B, S, 1
        # run Embedding layet, position encoding
        # Then Encode
        # Run decoder steps to get logits
        # predict sequence, compute loss. Return - prediction and loss
        pass