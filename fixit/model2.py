import math
import torch
import torch.nn as nn


# ============================================================
# 1. EMBEDDINGS
# Token IDs -> Token vectors + Position vectors
# ============================================================
class Embeddings(nn.Module):
    def __init__(self, vocab_size, d_model, max_len=256, pad_id=0, dropout=0.1):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_len = max_len

        self.tok = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos = nn.Embedding(max_len, d_model)
        self.drop_out = nn.Dropout(dropout)

    def forward(self, ids, verbose=False):
        batch_size, sequence_length = ids.shape
        if sequence_length > self.max_len:
            raise ValueError(f"Sequence length {sequence_length} > max_len {self.max_len}")

        if verbose:
            print("\n========== EMBEDDINGS ==========")
            print("Input token IDs:", ids.shape)

        positions = torch.arange(sequence_length, device=ids.device)
        token_vectors = self.tok(ids)
        position_vectors = self.pos(positions)

        X = self.drop_out(token_vectors + position_vectors)

        if verbose:
            print("After token + pos + dropout:", X.shape)

        return X


# ============================================================
# 2. MASKS & SCALED DOT-PRODUCT ATTENTION
# ============================================================
def padding_mask(ids, pad_id=0):
    """(B, L) -> (B, 1, 1, L): True = valid token, False = <pad>"""
    return (ids != pad_id).unsqueeze(1).unsqueeze(2)


def causal_mask(seq_len, device=None):
    """(1, 1, L, L): Lower triangular matrix so token i only sees 0..i"""
    return torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device)).unsqueeze(0).unsqueeze(0)


def scaled_dot_product_attention(Q, K, V, mask=None, dropout=None):
    d_k = Q.size(-1)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)

    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))

    weights = torch.softmax(scores, dim=-1)
    if dropout is not None:
        weights = dropout(weights)

    context = torch.matmul(weights, V)
    return context, weights


# ============================================================
# 3. MULTI-HEAD ATTENTION
# Supports both Self-Attention (x_q == x_kv) and Cross-Attention (x_q != x_kv)
# ============================================================
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.wq = nn.Linear(d_model, d_model)
        self.wk = nn.Linear(d_model, d_model)
        self.wv = nn.Linear(d_model, d_model)
        self.wo = nn.Linear(d_model, d_model)

        self.drop = nn.Dropout(dropout)

    def _split_heads(self, x):
        batch_size, seq_len, _ = x.shape
        return x.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)

    def _merge_heads(self, x):
        batch_size, _, seq_len, _ = x.shape
        return x.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)

    def forward(self, x_q, x_kv, mask=None, verbose=False):
        if verbose:
            print("\n---------- MULTI-HEAD ATTENTION ----------")
            print("x_q:", x_q.shape, "| x_kv:", x_kv.shape)

        Q = self._split_heads(self.wq(x_q))
        K = self._split_heads(self.wk(x_kv))
        V = self._split_heads(self.wv(x_kv))

        context, weights = scaled_dot_product_attention(Q, K, V, mask=mask, dropout=self.drop)
        merged = self._merge_heads(context)
        output = self.wo(merged)

        if verbose:
            print("MHA output:", output.shape, "| Weights:", weights.shape)

        return output, weights


# ============================================================
# 4. FEED FORWARD NETWORK
# ============================================================
class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.drop = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, X, verbose=False):
        if verbose:
            print("\n---------- FEED FORWARD ----------")
            print("FFN input:", X.shape)

        X = self.linear2(self.drop(torch.relu(self.linear1(X))))

        if verbose:
            print("FFN output:", X.shape)
        return X


# ============================================================
# 5. ENCODER LAYER & ENCODER
# ============================================================
class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, X, src_mask, verbose=False):
        if verbose:
            print("\n--- ENCODER LAYER ---")

        # 1. Self-Attention + Residual + Norm
        attn_out, weights = self.attn(X, X, mask=src_mask, verbose=verbose)
        X = self.norm1(X + self.drop(attn_out))

        # 2. Feed Forward + Residual + Norm
        ff_out = self.ff(X, verbose=verbose)
        output = self.norm2(X + self.drop(ff_out))

        return output, weights


class Encoder(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, d_ff, num_layers,
                 max_len=256, pad_id=0, dropout=0.1):
        super().__init__()
        self.emb = Embeddings(vocab_size, d_model, max_len, pad_id, dropout)
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)]
        )

    def forward(self, src, src_mask, verbose=False):
        if verbose:
            print("\n================ ENCODER ================")

        X = self.emb(src, verbose=verbose)
        all_weights = []

        for i, layer in enumerate(self.layers):
            if verbose:
                print(f"\n[Encoder Layer {i + 1}]")
            X, weights = layer(X, src_mask, verbose=verbose)
            all_weights.append(weights)

        return X, all_weights


# ============================================================
# 6. DECODER LAYER & DECODER
# ============================================================
class DecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)

        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)

        self.ff = FeedForward(d_model, d_ff, dropout)
        self.norm3 = nn.LayerNorm(d_model)

        self.drop = nn.Dropout(dropout)

    def forward(self, X, memory, tgt_mask, src_mask, verbose=False):
        if verbose:
            print("\n--- DECODER LAYER ---")

        # 1. Masked Self-Attention (look only at past target tokens)
        self_out, self_w = self.self_attn(X, X, mask=tgt_mask, verbose=verbose)
        X = self.norm1(X + self.drop(self_out))

        # 2. Cross-Attention (Query = Decoder X, Key/Value = Encoder memory)
        cross_out, cross_w = self.cross_attn(X, memory, mask=src_mask, verbose=verbose)
        X = self.norm2(X + self.drop(cross_out))

        # 3. Feed Forward
        ff_out = self.ff(X, verbose=verbose)
        output = self.norm3(X + self.drop(ff_out))

        return output, self_w, cross_w


class Decoder(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, d_ff, num_layers,
                 max_len=256, pad_id=0, dropout=0.1):
        super().__init__()
        self.emb = Embeddings(vocab_size, d_model, max_len, pad_id, dropout)
        self.layers = nn.ModuleList(
            [DecoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)]
        )

    def forward(self, tgt_in, memory, tgt_mask, src_mask, verbose=False):
        if verbose:
            print("\n================ DECODER ================")

        X = self.emb(tgt_in, verbose=verbose)
        all_self_weights = []
        all_cross_weights = []

        for i, layer in enumerate(self.layers):
            if verbose:
                print(f"\n[Decoder Layer {i + 1}]")
            X, self_w, cross_w = layer(X, memory, tgt_mask, src_mask, verbose=verbose)
            all_self_weights.append(self_w)
            all_cross_weights.append(cross_w)

        return X, all_self_weights, all_cross_weights


# ============================================================
# 7. FULL ENCODER-DECODER TRANSFORMER MODEL
# ============================================================
class TransformerModel(nn.Module):
    def __init__(self, vocab_size, d_model=64, num_heads=4, d_ff=256,
                 num_enc_layers=3, num_dec_layers=3, max_len=256, pad_id=0, dropout=0.1):
        super().__init__()
        self.pad_id = pad_id
        self.encoder = Encoder(vocab_size, d_model, num_heads, d_ff, num_enc_layers, max_len, pad_id, dropout)
        self.decoder = Decoder(vocab_size, d_model, num_heads, d_ff, num_dec_layers, max_len, pad_id, dropout)
        self.out = nn.Linear(d_model, vocab_size)

    def make_masks(self, src, tgt_in):
        src_mask = padding_mask(src, self.pad_id)  # (B, 1, 1, S)
        T = tgt_in.size(1)
        tgt_mask = padding_mask(tgt_in, self.pad_id) & causal_mask(T, src.device)  # (B, 1, T, T)
        return src_mask, tgt_mask

    def forward(self, src, tgt_in, verbose=False):
        src_mask, tgt_mask = self.make_masks(src, tgt_in)

        # Encode input sequence
        memory, enc_weights = self.encoder(src, src_mask, verbose=verbose)

        # Decode target sequence using encoder memory
        dec_out, dec_self_w, dec_cross_w = self.decoder(
            tgt_in, memory, tgt_mask, src_mask, verbose=verbose
        )

        # Project to vocabulary logits
        logits = self.out(dec_out)  # (B, T, vocab_size)
        return logits

    @torch.no_grad()
    def generate(self, src, bos_id, eos_id, max_new=20):
        """Autoregressive greedy decoding (generates one token at a time)."""
        self.eval()
        src_mask = padding_mask(src, self.pad_id)
        memory, _ = self.encoder(src, src_mask, verbose=False)

        B = src.size(0)
        ys = torch.full((B, 1), bos_id, dtype=torch.long, device=src.device)
        done = torch.zeros(B, dtype=torch.bool, device=src.device)

        for _ in range(max_new):
            T = ys.size(1)
            tgt_mask = causal_mask(T, src.device)
            dec_out, _, _ = self.decoder(ys, memory, tgt_mask, src_mask, verbose=False)

            # Take logits of only the last generated position
            next_token_logits = self.out(dec_out[:, -1, :])
            probs = torch.softmax(next_token_logits, dim=-1)
            next_id = torch.argmax(probs, dim=-1)

            # Keep padding once EOS is reached
            next_id = torch.where(done, torch.full_like(next_id, self.pad_id), next_id)
            ys = torch.cat([ys, next_id.unsqueeze(1)], dim=1)

            done = done | (next_id == eos_id)
            if done.all():
                break

        return ys[:, 1:]  # exclude initial <bos> token


# ============================================================
# 8. TEST
# ============================================================
if __name__ == "__main__":
    torch.manual_seed(42)

    VOCAB_SIZE = 100
    PAD_ID = 0
    BOS_ID = 1
    EOS_ID = 2

    model = TransformerModel(
        vocab_size=VOCAB_SIZE,
        d_model=64,
        num_heads=4,
        d_ff=256,
        num_enc_layers=2,
        num_dec_layers=2,
        pad_id=PAD_ID,
    )

    # Batch of 2 source sequences (length 4) and shifted target sequences (length 3)
    src = torch.tensor([
        [1, 10, 11, 2],
        [1, 12, 2,  0]
    ])
    tgt_in = torch.tensor([
        [1, 20, 21],
        [1, 22, 0]
    ])

    print("Running forward pass with shape tracing...")
    logits = model(src, tgt_in, verbose=True)

    print("\n====================================")
    print("             FINAL RESULTS")
    print("====================================")
    print("Source shape :", src.shape)
    print("Target shape :", tgt_in.shape)
    print("Logits shape :", logits.shape)

    generated_ids = model.generate(src, bos_id=BOS_ID, eos_id=EOS_ID, max_new=6)
    print("Generated IDs (untrained):", generated_ids)