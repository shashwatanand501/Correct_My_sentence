"""FixIt transformer, built from scratch.

Bricks:
  6.1 Embeddings          ids -> vectors (+ position)
  6.2 attention()         letters look at each other  (+ padding / causal masks)
  6.3 MultiHeadAttention  several readers at once
  6.4 Encoder             reads the WRONG sentence
  6.5 Decoder             writes the RIGHT sentence, letter by letter
  6.6 FixItModel          encoder + decoder + output layer, and generate()
"""
import math

import torch
import torch.nn as nn


# ---------------------------------------------------------------- 6.1 Embeddings
class Embeddings(nn.Module):
    """ids (B, L) -> vectors (B, L, d_model): 'which character' + 'which position'."""

    def __init__(self, vocab_size, d_model, max_len=256, pad_id=0, dropout=0.1):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)  # one card per character
        self.pos = nn.Embedding(max_len, d_model)                         # one card per seat
        self.drop = nn.Dropout(dropout)
        self.max_len = max_len

    def forward(self, ids):
        B, L = ids.shape
        if L > self.max_len:
            raise ValueError(f"sequence length {L} > max_len {self.max_len}")
        positions = torch.arange(L, device=ids.device)      # (L,)  0, 1, 2, ... L-1
        x = self.tok(ids) + self.pos(positions)             # (B,L,D) + (L,D) -> (B,L,D)
        return self.drop(x)


# ---------------------------------------------------------------- 6.2 Attention + masks
def attention(q, k, v, mask=None):
    """softmax(Q·Kᵀ / √d_k) · V
    q: (..., Lq, dk)   k: (..., Lk, dk)   v: (..., Lk, dv)
    mask: True = allowed to look, False = blocked
    """
    d_k = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)          # (..., Lq, Lk)  score table
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))      # blocked -> -inf -> weight 0
    weights = scores.softmax(dim=-1)                           # each row sums to 1
    return weights @ v, weights


def padding_mask(ids, pad_id=0):
    """(B, L) -> (B, 1, 1, L): False where the letter is <pad> (empty seat)."""
    return (ids != pad_id)[:, None, None, :]


def causal_mask(L, device=None):
    """(1, 1, L, L): position i may look at 0..i only (no peeking at the future)."""
    return torch.tril(torch.ones(L, L, dtype=torch.bool, device=device))[None, None]


# ---------------------------------------------------------------- 6.3 Multi-head attention
class MultiHeadAttention(nn.Module):
    """Several small readers (heads) instead of one big one."""

    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.h = n_heads
        self.d_k = d_model // n_heads
        self.wq = nn.Linear(d_model, d_model)      # what QUESTION to ask
        self.wk = nn.Linear(d_model, d_model)      # what LABEL to show
        self.wv = nn.Linear(d_model, d_model)      # what INFO to give
        self.wo = nn.Linear(d_model, d_model)      # how to MIX the heads
        self.drop = nn.Dropout(dropout)
        self.last_weights = None

    def _split(self, x):                           # (B, L, D) -> (B, H, L, d_k)
        B, L, _ = x.shape
        return x.view(B, L, self.h, self.d_k).transpose(1, 2)

    def _merge(self, x):                           # (B, H, L, d_k) -> (B, L, D)
        B, H, L, d_k = x.shape
        return x.transpose(1, 2).contiguous().view(B, L, H * d_k)

    def forward(self, x_q, x_kv, mask=None):
        q = self._split(self.wq(x_q))
        k = self._split(self.wk(x_kv))
        v = self._split(self.wv(x_kv))
        out, w = attention(q, k, v, mask)
        self.last_weights = w.detach()
        return self.wo(self._merge(self.drop(out)))


# ---------------------------------------------------------------- 6.4 Encoder
class FeedForward(nn.Module):
    """Each letter thinks on its own: d_model -> d_ff -> d_model."""

    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x):
        return self.net(x)


class EncoderLayer(nn.Module):
    """One round: 👀 look at each other -> 🧠 think alone."""

    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, src_mask):
        h = self.norm1(x)
        x = x + self.drop(self.attn(h, h, src_mask))       # look, ADD to the card
        x = x + self.drop(self.ff(self.norm2(x)))          # think, ADD to the card
        return x


class Encoder(nn.Module):
    """Reads the WRONG sentence: ids (B, S) -> understood cards (B, S, D)."""

    def __init__(self, vocab_size, d_model, n_heads, d_ff, n_layers,
                 max_len=256, pad_id=0, dropout=0.1):
        super().__init__()
        self.emb = Embeddings(vocab_size, d_model, max_len, pad_id, dropout)
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       
        self.norm = nn.LayerNorm(d_model)

    def forward(self, src, src_mask):
        x = self.emb(src)
        for layer in self.layers:
            x = layer(x, src_mask)
        return self.norm(x)


# ---------------------------------------------------------------- 6.5 Decoder
class DecoderLayer(nn.Module):
    """One round: 👀 look at what I wrote so far -> 📖 look at the wrong sentence -> 🧠 think."""

    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm3 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, memory, tgt_mask, src_mask):
        h = self.norm1(x)
        x = x + self.drop(self.self_attn(h, h, tgt_mask))             # my own letters (no future)
        h = self.norm2(x)
        x = x + self.drop(self.cross_attn(h, memory, src_mask))       # the encoder's notes
        x = x + self.drop(self.ff(self.norm3(x)))                     # think alone
        return x


class Decoder(nn.Module):
    """Writes the RIGHT sentence: tgt_in ids (B, T) + encoder notes -> cards (B, T, D)."""

    def __init__(self, vocab_size, d_model, n_heads, d_ff, n_layers,
                 max_len=256, pad_id=0, dropout=0.1):
        super().__init__()
        self.emb = Embeddings(vocab_size, d_model, max_len, pad_id, dropout)
        self.layers = nn.ModuleList(
            [DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, tgt_in, memory, tgt_mask, src_mask):
        x = self.emb(tgt_in)
        for layer in self.layers:
            x = layer(x, memory, tgt_mask, src_mask)
        return self.norm(x)


# ---------------------------------------------------------------- 6.6 Full model
class FixItModel(nn.Module):
    """wrong sentence ids -> scores for the next letter at every position."""

    def __init__(self, vocab_size, d_model=128, n_heads=4, d_ff=512,
                 n_enc_layers=3, n_dec_layers=3, max_len=256, pad_id=0, dropout=0.1):
        super().__init__()
        self.pad_id = pad_id
        self.encoder = Encoder(vocab_size, d_model, n_heads, d_ff, n_enc_layers,
                               max_len, pad_id, dropout)
        self.decoder = Decoder(vocab_size, d_model, n_heads, d_ff, n_dec_layers,
                               max_len, pad_id, dropout)
        self.out = nn.Linear(d_model, vocab_size)      # card -> one score per character

    def make_masks(self, src, tgt_in):
        src_mask = padding_mask(src, self.pad_id)                                   # (B,1,1,S)
        T = tgt_in.size(1)
        tgt_mask = padding_mask(tgt_in, self.pad_id) & causal_mask(T, src.device)   # (B,1,T,T)
        return src_mask, tgt_mask

    def forward(self, src, tgt_in):
        src_mask, tgt_mask = self.make_masks(src, tgt_in)
        memory = self.encoder(src, src_mask)                     # read the wrong sentence
        x = self.decoder(tgt_in, memory, tgt_mask, src_mask)     # write, using those notes
        return self.out(x)                                       # (B, T, vocab) scores (logits)

    @torch.no_grad()
    def generate(self, src, bos_id, eos_id, max_new=200):
        """Write the correction one letter at a time (greedy: always pick the best letter).
        Returns ids (B, n) WITHOUT <bos>, and the probability of each picked letter (B, n).
        """
        src_mask = padding_mask(src, self.pad_id)
        memory = self.encoder(src, src_mask)                     # read ONCE

        B = src.size(0)
        ys = torch.full((B, 1), bos_id, dtype=torch.long, device=src.device)   # start: <bos>
        probs = []
        done = torch.zeros(B, dtype=torch.bool, device=src.device)

        for _ in range(max_new):
            T = ys.size(1)
            tgt_mask = causal_mask(T, src.device)
            x = self.decoder(ys, memory, tgt_mask, src_mask)
            p = self.out(x[:, -1]).softmax(dim=-1)               # scores for the NEXT letter
            best_p, best_id = p.max(dim=-1)                      # pick the most likely letter
            best_id = torch.where(done, torch.full_like(best_id, self.pad_id), best_id)
            ys = torch.cat([ys, best_id[:, None]], dim=1)
            probs.append(torch.where(done, torch.ones_like(best_p), best_p))
            done = done | (best_id == eos_id)
            if done.all():
                break

        return ys[:, 1:], torch.stack(probs, dim=1)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    torch.manual_seed(0)
    model = FixItModel(vocab_size=70)
    model.eval()
    print(f"parameters: {count_params(model):,}")

    src = torch.tensor([[1, 30, 31, 32, 2, 0], [1, 33, 34, 35, 36, 2]])   # 2 fake wrong sentences
    tgt_in = torch.tensor([[1, 30, 31, 32], [1, 33, 34, 35]])             # fake right, shifted
    logits = model(src, tgt_in)
    print("src    :", tuple(src.shape))
    print("tgt_in :", tuple(tgt_in.shape))
    print("logits :", tuple(logits.shape), "  <- (B, T, vocab): a score for every character")

    ids, p = model.generate(src, bos_id=1, eos_id=2, max_new=10)
    print("untrained output ids:", ids[0].tolist(), "  <- random, it hasn't learned yet")