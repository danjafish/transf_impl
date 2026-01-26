import math

import numpy as np
import torch
from torch import nn

from layers import DecoderLayer, EncoderLayer
from support import make_src_key_padding_mask
import torch.nn.functional as F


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
            max_len (int): Maximum sequence length to precompute.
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
    def __init__(
        self,
        n_layers,
        input_dim,
        feature_dim,
        attn_dropout_p=0.0,
        ffn_dropout=0.0,
        n_heads=4,
    ):
        super().__init__()
        self.n_layers = n_layers
        self.encoder_list = nn.ModuleList(
            [
                EncoderLayer(
                    input_dim, feature_dim, attn_dropout_p, ffn_dropout, n_heads
                )
                for _ in range(self.n_layers)
            ]
        )

    def forward(self, x, attn_mask=None):
        for l in self.encoder_list:
            x = l(x, attn_mask)
        return x


class Decoder(nn.Module):
    def __init__(
        self,
        n_layers,
        input_dim,
        feature_dim,
        attn_dropout_p=0.0,
        ffn_dropout=0.0,
        n_heads=4,
    ):
        super().__init__()
        self.n_layers = n_layers
        self.decoder_list = nn.ModuleList(
            [
                DecoderLayer(
                    input_dim, feature_dim, attn_dropout_p, ffn_dropout, n_heads
                )
                for _ in range(self.n_layers)
            ]
        )

    def forward(self, input, data, sa_mask=None, attn_mask=None):
        x = input
        for l in self.decoder_list:
            x = l(x, data, sa_mask, attn_mask)
        return x


class Transformer(nn.Module):
    def __init__(
        self,
        emb_dim,
        feature_dim,
        n_encoders,
        n_decoders,
        tgt_vocab_size,
        src_vocab_size,
        max_len,
        n_heads=4,
        padding_idx=0,
        attn_dropout=0.0,
        ffn_dropout=0.0,
    ):
        super().__init__()

        self.emb_dim = emb_dim
        self.max_len = max_len
        self.padding_idx = padding_idx

        self.encoder = Encoder(
            n_layers=n_encoders,
            input_dim=emb_dim,
            feature_dim=feature_dim,
            attn_dropout_p=attn_dropout,
            ffn_dropout=ffn_dropout,
            n_heads=n_heads,
        )

        self.decoder = Decoder(
            n_layers=n_decoders,
            input_dim=emb_dim,
            feature_dim=feature_dim,
            attn_dropout_p=attn_dropout,
            ffn_dropout=ffn_dropout,
            n_heads=n_heads,
        )

        self.PE = PositionalEncoding(embed_dim=emb_dim, max_len=max_len)

        self.source_embedding = nn.Embedding(
            src_vocab_size, embedding_dim=emb_dim, padding_idx=padding_idx
        )
        self.target_embedding = nn.Embedding(
            tgt_vocab_size, embedding_dim=emb_dim, padding_idx=padding_idx
        )

        self.lm_head = nn.Linear(emb_dim, tgt_vocab_size)

    def encode(self, x, encoder_mask=None):
        return self.encoder(x, encoder_mask)

    def decoder_step(self):
        # TODO: that's for inference - define later
        pass

    def decode(self, x, memory, sa_mask=None, ca_mask=None):
        # only train & eval, no inference  - teacher forcing
        # x: ground truth, after embeddind and positional encoding steps, B,T-1,emb_dim (no eos token)
        # memory - B, S, emb_dim - encoder output.
        # sa_mask - self attention mask, causal
        # ca_mask - cross attention mask, full
        # run decoding layers with teacher forcing
        # based on last hidden state output (B, T-1, D), make an MLP prediction for the full sequence at once
        # return hidden
        # return: B, T-1, vocab_tgt (no bos token)
        return self.decoder(x, memory, sa_mask, ca_mask)

    def generate(
            self,
            src_ids: torch.Tensor,
            bos_token: int,
            eos_token: int,
            strategy: str = "greedy",
            beam_size: int = 4,
            len_penalty: float = 0.6,
    ):
        """
        src_ids: [B, S]
        returns: [B, <=max_len] (token ids)
        """
        device = src_ids.device
        B, S = src_ids.size()

        src_pad_mask = make_src_key_padding_mask(src_ids, self.padding_idx)  # [B,1,1,S]

        self.eval()
        with torch.no_grad():
            # encode once
            src_emb = math.sqrt(self.emb_dim) * self.source_embedding(src_ids)
            src_emb = src_emb + self.PE.get(S, device=device, dtype=src_emb.dtype)
            memory = self.encoder(src_emb, src_pad_mask)

            max_steps = self.PE.max_len  # hard cap by PE table

            if strategy == "greedy":
                generated = torch.full((B, 1), bos_token, device=device, dtype=torch.long)
                finished = torch.zeros((B, 1), device=device, dtype=torch.bool)

                for _ in range(max_steps - 1):
                    T = generated.size(1)
                    tgt_emb = math.sqrt(self.emb_dim) * self.target_embedding(generated)
                    tgt_emb = tgt_emb + self.PE.get(T, device=device, dtype=tgt_emb.dtype)

                    hidden = self.decoder(tgt_emb, memory, attn_mask=src_pad_mask)
                    logits = self.lm_head(hidden[:, -1, :])  # [B, V]

                    next_tok = torch.argmax(logits, dim=-1).view(B, 1)
                    finished = finished | (next_tok == eos_token)
                    next_tok[finished] = eos_token
                    generated = torch.cat([generated, next_tok], dim=1)

                    if finished.all():
                        break
                return generated

            if strategy != "beam":
                raise RuntimeError("strategy must be 'greedy' or 'beam'")

            # -------- beam search --------
            K = beam_size
            # expand memory + mask to [B*K, ...]
            memory = memory.repeat_interleave(K, dim=0)  # [B*K, S, D]
            src_pad_mask = src_pad_mask.repeat_interleave(K, dim=0)  # [B*K,1,1,S]

            # sequences and scores per beam
            seqs = torch.full((B * K, 1), bos_token, device=device, dtype=torch.long)
            scores = torch.full((B, K), float("-inf"), device=device)
            scores[:, 0] = 0.0
            scores = scores.view(B * K)  # [B*K]

            finished = torch.zeros((B * K,), device=device, dtype=torch.bool)

            for t in range(1, max_steps):
                T = seqs.size(1)
                tgt_emb = math.sqrt(self.emb_dim) * self.target_embedding(seqs)
                tgt_emb = tgt_emb + self.PE.get(T, device=device, dtype=tgt_emb.dtype)

                hidden = self.decoder(tgt_emb, memory, attn_mask=src_pad_mask)
                logits = self.lm_head(hidden[:, -1, :])  # [B*K, V]
                logp = F.log_softmax(logits, dim=-1)  # [B*K, V]

                # don't expand finished beams: force EOS
                if finished.any():
                    logp[finished] = float("-inf")
                    logp[finished, eos_token] = 0.0

                V = logp.size(-1)
                # candidate scores: [B*K, V] + [B*K,1] -> [B*K,V]
                cand_scores = scores[:, None] + logp

                # reshape to per-batch: [B, K*V]
                cand_scores = cand_scores.view(B, K * V)

                # take top K per batch
                topk_scores, topk_idx = torch.topk(cand_scores, k=K, dim=-1)  # [B,K]

                # derive which old beam and which token
                beam_idx = topk_idx // V  # [B,K]
                tok_idx = topk_idx % V  # [B,K]

                # gather previous sequences
                prev_seqs = seqs.view(B, K, -1)
                gathered = prev_seqs.gather(
                    1, beam_idx.unsqueeze(-1).expand(B, K, prev_seqs.size(-1))
                )  # [B,K,T]

                # append new tokens
                new_seqs = torch.cat([gathered, tok_idx.unsqueeze(-1)], dim=-1)  # [B,K,T+1]

                # update finished flags
                new_finished = (tok_idx == eos_token)
                # also keep finished if the selected previous beam was finished
                prev_finished = finished.view(B, K).gather(1, beam_idx)
                new_finished = new_finished | prev_finished

                # flatten back
                seqs = new_seqs.view(B * K, -1)
                scores = topk_scores.view(B * K)
                finished = new_finished.view(B * K)

                # stop if all beams in all batches finished
                if finished.view(B, K).all():
                    break

            # choose best beam with length penalty
            # length = number of tokens until first EOS (or full length)
            seqs_bk = seqs.view(B, K, -1)
            scores_bk = scores.view(B, K)

            # compute lengths
            eos_mask = (seqs_bk == eos_token)
            # first eos position; if no eos -> full len
            Tfinal = seqs_bk.size(-1)
            idx = torch.arange(Tfinal, device=device).view(1, 1, -1)
            eos_pos = torch.where(eos_mask, idx, torch.full_like(idx, Tfinal))
            lengths = eos_pos.min(dim=-1).values  # [B,K]
            lengths = torch.clamp(lengths, min=1).to(scores_bk.dtype)

            lp = ((5.0 + lengths) / 6.0) ** len_penalty
            norm_scores = scores_bk / lp

            best = torch.argmax(norm_scores, dim=-1)  # [B]
            out = seqs_bk[torch.arange(B, device=device), best]  # [B, T]

            return out

    def forward(self, src_ids, tgt_ids, src_pad_mask=None, tgt_pad_mask=None):
        # for train and eval
        # input tokens - B, S
        # run Embedding layer, position encoding
        # Then Encode
        # Run decoder to get logits
        # predict sequence, compute loss. Return - logits
        # loss will be computed outside
        S = src_ids.size(1)
        T = tgt_ids.size(1)
        if src_pad_mask is None:
            src_pad_mask = make_src_key_padding_mask(
                src_ids, self.padding_idx
            )  # [B,1,1,S]

        src_emb = math.sqrt(self.emb_dim) * self.source_embedding(src_ids)
        src_emb += self.PE.get(S, device=src_emb.device, dtype=src_emb.dtype)

        # decoder input is shifted: exclude last token
        tgt_in = tgt_ids[:, :-1]
        tgt_emb = math.sqrt(self.emb_dim) * self.target_embedding(tgt_in)
        tgt_emb += self.PE.get(T - 1, device=tgt_emb.device, dtype=tgt_emb.dtype)

        if tgt_pad_mask is None:
            tgt_pad_mask = (tgt_in != self.padding_idx)  # [B, T-1]
            tgt_pad_mask[:, 0] = True  # keep BOS even though id==pad_id
            tgt_pad_mask = tgt_pad_mask[:, None, None, :]  # [B,1,1,T-1]
        else:
            if tgt_pad_mask.dim() == 2:
                tgt_pad_mask = tgt_pad_mask[:, None, None, :].bool()
            else:
                tgt_pad_mask = tgt_pad_mask.bool()
            tgt_pad_mask[:, :, :, 0] = True  # same BOS fix

        memory = self.encoder(src_emb, src_pad_mask)

        logits = self.lm_head(self.decode(tgt_emb, memory, tgt_pad_mask, src_pad_mask))

        return logits
