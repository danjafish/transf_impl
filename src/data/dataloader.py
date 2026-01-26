import torch
from transformers import AutoTokenizer

# for de→en
tokenizer_de_en = AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-de-en")


class MyGPTDataset(torch.utils.data.Dataset):
    def __init__(self, dataset):
        super().__init__()
        self.dataset = dataset

    def __getitem__(self, i):
        en = self.dataset[i]["en"]
        de = self.dataset[i]["de"]
        return de, en

    def __len__(self):
        return len(self.dataset)


def gpt_collate_fn(batch):
    de_texts = [x[0] for x in batch]  # source (de)
    en_texts = [x[1] for x in batch]  # target (en)

    de_tokens = tokenizer_de_en(
        de_texts, return_tensors="pt", padding=True, truncation=True
    )
    en_tokens = tokenizer_de_en(
        text_target=en_texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
    )

    src_ids = de_tokens["input_ids"]  # [B, S]
    tgt_ids = en_tokens["input_ids"]  # [B, T] (already padded)

    bos_id = tokenizer_de_en.pad_token_id  # BOS = PAD for this tokenizer
    bos_col = torch.full((tgt_ids.size(0), 1), bos_id, dtype=tgt_ids.dtype)

    tgt_ids = torch.cat([bos_col, tgt_ids], dim=1)  # [B, T+1], still padded

    return src_ids, tgt_ids
