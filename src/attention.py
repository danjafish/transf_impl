import math

import torch
from torch import nn


def scaled_dot_product_attention(
    query, key, value, attn_mask=None, is_causal=False, dropout_p=0.0
):
    """
    Simple implementation of vanilla attention

    Input:
        query: Tensor of shape B, ..., H, S, d
        key: Tensor of shape B, ..., H, L, d
        value: Tensor of shape B, ..., H, L, d2

    Output:
        Z: Tensor of shape B, ..., H, S, d2
    """
    # get relevant shapes
    B = query.shape[0]
    S, d = query.shape[-2:]
    L, d2 = value.shape[-2:]
    scaled_factor = math.sqrt(query.shape[-1])
    W = torch.matmul(query, key.transpose(-2, -1))  # shape (B, ..., S, L)
    if is_causal:
        S = query.shape[-2]
        L = key.shape[-2]
        i = torch.arange(S, device=W.device).unsqueeze(1)  # (S, 1)
        j = torch.arange(L, device=W.device).unsqueeze(0)  # (1, L)
        causal = (j <= i)  # (S, L)
        if attn_mask is None:
            attn_mask = causal
        else:
            attn_mask = attn_mask.to(device=W.device) & causal

    if attn_mask is not None:
        attn_mask = attn_mask.to(device=W.device)
        attn_mask = torch.broadcast_to(attn_mask, W.size())
        W = W.masked_fill(~attn_mask, float("-inf"))

    Z = torch.nn.functional.softmax(W / scaled_factor, dim=-1)  # shape (B, ..., S)
    if dropout_p:
        Z = torch.dropout(Z, dropout_p, train=True)
    Z = Z @ value

    return Z


class MultiHeadAttention(nn.Module):
    def __init__(self, input_dim, feature_dim, attn_dropout_p=0.0, n_heads=4):
        super().__init__()
        self.n_heads = n_heads
        self.q_projection = nn.Linear(input_dim, feature_dim)
        self.k_projection = nn.Linear(input_dim, feature_dim)
        self.v_projection = nn.Linear(input_dim, feature_dim)
        self.output_projection = nn.Linear(feature_dim, input_dim)
        self.attn_dropout_p = attn_dropout_p
        assert feature_dim % n_heads == 0, "Input dim should be divisiable by n_heads"

    def forward(self, input, data, mask=None, is_causal=False):
        """
        Block that does Multi Head Attention

        input: tensor, shape (B, S, d) - input features
        data: tensor, shape (B, L, d2) - content features
        mask - attention mask
        is_causal - apply lower part of matrix as mask
        """
        # project
        Q = self.q_projection(input)
        K = self.k_projection(data)
        V = self.v_projection(data)

        B, Sq, Cq = Q.shape
        B, Sk, Ck = K.shape
        B, Sv, Cv = V.shape

        assert Sk == Sv
        assert Cq == Cv == Ck

        H = self.n_heads
        dq = Cq // H
        dk = Ck // H
        dv = Cv // H
        # SDPA
        Q = Q.reshape(B, Sq, H, dq).transpose(1, 2)
        K = K.reshape(B, Sk, H, dk).transpose(1, 2)
        V = V.reshape(B, Sv, H, dv).transpose(1, 2)

        # print(Q.shape, K.shape, V.shape)

        Z = scaled_dot_product_attention(
            Q,
            K,
            V,
            attn_mask=mask,
            is_causal=is_causal,
            dropout_p=self.attn_dropout_p if self.training else 0.0,
        )
        Z = Z.transpose(1, 2).contiguous()
        Z = Z.view(B, Sq, Cv)
        Z = self.output_projection(Z)

        return Z
