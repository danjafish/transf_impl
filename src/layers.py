from torch import nn

from attention import MultiHeadAttention


class FeedForward(nn.Module):
    def __init__(self, input_dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.linear1 = nn.Linear(input_dim, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, input_dim)
        self.drop = nn.Dropout(dropout)
        self.act = nn.GELU()

    def forward(self, x):
        """

        :param x: B, S, d
        :return: B, S, d
        """
        out = self.linear1(x)
        out = self.act(out)
        out = self.drop(out)
        out = self.linear2(out)
        out = self.drop(out)
        return out


class EncoderLayer(nn.Module):
    def __init__(
        self, input_dim, feature_dim, attn_dropout_p=0.0, ffn_dropout=0.0, n_heads=4
    ):
        super().__init__()
        self.mha = MultiHeadAttention(
            input_dim, feature_dim, attn_dropout_p=attn_dropout_p, n_heads=n_heads
        )
        self.pre_norm = nn.LayerNorm(input_dim)
        self.post_norm = nn.LayerNorm(input_dim)
        self.ffn = FeedForward(input_dim, input_dim * 4, dropout=ffn_dropout)

    def forward(self, x, attn_mask=None):
        x = x + self.mha(self.pre_norm(x), self.pre_norm(x), mask=attn_mask)
        x = x + self.ffn(self.post_norm(x))
        return x


class DecoderLayer(nn.Module):
    def __init__(self, input_dim, feature_dim, attn_dropout_p=0.0, ffn_dropout=0.0, n_heads=4):
        super().__init__()
        self.sa = MultiHeadAttention(input_dim, feature_dim, attn_dropout_p=attn_dropout_p, n_heads=n_heads)
        self.ca = MultiHeadAttention(input_dim, feature_dim, attn_dropout_p=attn_dropout_p, n_heads=n_heads)

        self.pre_norm = nn.LayerNorm(input_dim)
        self.pre_ca_norm = nn.LayerNorm(input_dim)
        self.memory_norm = nn.LayerNorm(input_dim)
        self.post_ca_norm = nn.LayerNorm(input_dim)
        self.ffn = FeedForward(input_dim, input_dim * 4, dropout=ffn_dropout)

    def forward(self, input, data, sa_mask=None, attn_mask=None):
        # SA: causal + (optional) padding mask
        x = input + self.sa(
            self.pre_norm(input),
            self.pre_norm(input),
            mask=sa_mask,
            is_causal=True,
        )

        # CA: mask should be source padding mask
        x = x + self.ca(
            self.pre_ca_norm(x),
            self.memory_norm(data),
            mask=attn_mask,
            is_causal=False,
        )

        return x + self.ffn(self.post_ca_norm(x))
