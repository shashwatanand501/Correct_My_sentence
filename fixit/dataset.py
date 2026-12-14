import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader
import math
from fixit.evaluate import load_rows


class PairDataset(Dataset):

    def __init__(self, rows, tokenizer):
        self.rows = rows
        self.tok = tokenizer

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        src = torch.tensor(self.tok.encode(row["wrong"]), dtype=torch.long)
        tgt = torch.tensor(self.tok.encode(row["right"]), dtype=torch.long)
        return src, tgt


def make_collate(pad_id):
    """Build a function that turns a list of (src, tgt) into padded batch tensors."""

    def collate(batch):
        srcs = [src for src, tgt in batch]
        tgts = [tgt for src, tgt in batch]

        src = pad_sequence(srcs, batch_first=True, padding_value=pad_id)  # (B, S)
        tgt = pad_sequence(tgts, batch_first=True, padding_value=pad_id)  # (B, T)

        tgt_in = tgt[:, :-1]  # what the decoder READS:   <bos> T h e ...
        tgt_out = tgt[:, 1:]  # what it must PREDICT:     T h e ... <eos>
        return src, tgt_in, tgt_out

    return collate


def make_loader(path, tokenizer, batch_size=64, shuffle=True):
    rows = load_rows(path)
    ds = PairDataset(rows, tokenizer)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=make_collate(tokenizer.pad_id),
    )


if __name__ == "__main__":
    from fixit.tokenizer import CharTokenizer

    tok = CharTokenizer.load("data/processed/vocab.json")
    loader = make_loader(
        "data/processed/splits/train.csv", tok, batch_size=4, shuffle=False
    )

    src, tgt_in, tgt_out = next(iter(loader))
    print("batches per epoch (bs=4):", len(loader))
    print("src     shape:", tuple(src.shape))
    print("tgt_in  shape:", tuple(tgt_in.shape))
    print("tgt_out shape:", tuple(tgt_out.shape))
    print("\nrow 0 src ids:", src[0].tolist())
    print("row 0 wrong  :", tok.decode(src[0].tolist()))
    print("row 0 right  :", tok.decode(tgt_out[0].tolist()))
