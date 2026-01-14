import torch
from torch import nn


class TransLoss(nn.Module):
    def forward(self, logits: torch.Tensor, tgt_ids: torch.Tensor, pad_id):
        """
        0...T-1 - sequence tokens

        :param logits: shape B, T-1, vocab_size - predicted logits for each token 1,...,T-1
        :param tgt_ids: shape B, T - target ids for each token 0,...,T-1
        :param pad_id: pad id to exclude from loss
        :return:  mean reduction over all batches and all tokens
        """
        B, S, V = logits.shape
        tgt_ids_shifted = tgt_ids[:, 1:]
        loss = nn.functional.cross_entropy(
            logits.reshape(-1, V), tgt_ids_shifted.reshape(-1), ignore_index=pad_id
        )
        return loss


def train_step(
    model: nn.Module, batch: tuple, optimizer: torch.optim.Optimizer, loss_fn, pad_id
):
    model.train()
    src_ids, tgt_ids = batch
    tgt_ids = tgt_ids.to("cuda")
    src_ids = src_ids.to("cuda")

    logits = model(src_ids, tgt_ids)

    pred = torch.argmax(logits, -1)
    print("Prediction")
    print(pred)
    print("Ground Truth")
    print(tgt_ids)

    loss = loss_fn(logits, tgt_ids, pad_id)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    return loss.item()
