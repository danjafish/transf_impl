import torch


def make_src_key_padding_mask(src_ids: torch.Tensor, pad_id: int) -> torch.Tensor:
    """
    src_ids: [B, S]
    returns mask: [B, 1, 1, S]  (True = keep, False = mask out)
    """
    return (src_ids != pad_id)[:, None, None, :]
