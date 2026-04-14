"""
model.py — Minimal Transformer from scratch, written for interpretability.

Architecture: "Attention is All You Need" (Vaswani et al., 2017) with the
pre-LayerNorm variant from GPT-2 for training stability.

Residual stream view (the mech-interp mental model):
  A tensor `h` of shape [B, T, d_model] flows through the entire network.
  Every sublayer (attention, FFN) *reads* from this stream, computes a delta,
  and *adds* it back.  Nothing is ever overwritten — only accumulated.
  This makes it possible to decompose contributions of individual components.

Information flow:
  token ids
    → TokenEmbedding  (lookup + scale)
    → PositionalEncoding (add fixed sinusoids)
    → [TransformerBlock] × n_layers
        each block:
          LayerNorm → MultiHeadAttention → residual add
          LayerNorm → FeedForward        → residual add
    → final LayerNorm
    → Unembed (linear projection → vocab logits)
"""
import math                        # sqrt: for embedding scale and attention scaling factor

import torch                       # core tensor library
import torch.nn as nn              # learnable layers: Linear, Embedding, LayerNorm, Dropout
import torch.nn.functional as F    # stateless functions: softmax, cross_entropy, etc.
from einops import rearrange       # expressive tensor reshaping: 'b t (h d) -> b h t d'

from config import TransformerConfig


# ── 1. Input representation ───────────────────────────────────────────────────

class TokenEmbedding(nn.Module):
    """
    Lookup table: token id (int) → dense vector of size d_model.

    The vectors are learned end-to-end.  Similar tokens (in context) will
    develop similar vectors.  Scaled by √d_model so embedding magnitudes
    stay comparable to the positional encodings that get added on top.
    """

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.scale = math.sqrt(config.d_model)

    def forward(self, x):                          # x: [B T]  integer token ids
        # nn.Embedding is a lookup table: for each id, return the matching row of
        # the weight matrix (shape [vocab_size, d_model]).  No arithmetic — just indexing.
        return self.embedding(x) * self.scale      # multiply to keep magnitudes compatible with pos encoding


class PositionalEncoding(nn.Module):
    """
    Adds positional information to token embeddings.

    Attention is permutation-invariant — the model has no built-in sense of
    token order.  We solve this by adding fixed sinusoidal patterns that give
    each position a unique "fingerprint".

    Formulas (pos = position, k = dimension pair index, d = d_model):
        PE[pos, 2k]   = sin(pos / 10000^(2k/d))
        PE[pos, 2k+1] = cos(pos / 10000^(2k/d))

    Low-frequency dimensions → coarse position; high-frequency → fine position.
    Crucially, PE[pos+Δ] is a linear function of PE[pos], so the model can
    learn relative offsets from dot products in attention.
    """

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.dropout = nn.Dropout(config.dropout)

        pe  = torch.zeros(config.seq_len, config.d_model)       # [T d]  pre-allocate the full table
        pos = torch.arange(config.seq_len).unsqueeze(1).float() # [T 1]  positions [0,1,...,T-1] as a column
                                                                 # .unsqueeze(1): [T] → [T 1] so it
                                                                 # broadcasts with div_term [d/2] → [T d/2]

        # div_term[k] = 1 / 10000^(2k/d)  — computed in log-space to avoid overflow:
        # large k or d would make 10000^k astronomically large; exp(log(...)) stays stable
        dim_idx  = torch.arange(0, config.d_model, 2).float()   # [0, 2, 4, ..., d-2]  even dim indices
        div_term = torch.exp(dim_idx * -(math.log(10000.0) / config.d_model))

        pe[:, 0::2] = torch.sin(pos * div_term)  # 0::2 = columns 0,2,4,... (even indices) → sin
        pe[:, 1::2] = torch.cos(pos * div_term)  # 1::2 = columns 1,3,5,... (odd  indices) → cos
        # pos * div_term: [T 1] × [d/2] → [T d/2]  — every row gets every frequency band

        # register_buffer: pe is NOT a learned parameter (no gradient, not in optimizer),
        # but it IS model state: it is saved by state_dict and moved by .to(device)
        # rearrange adds a batch dim so pe [T d] → [1 T d] and broadcasts with x [B T d]
        self.register_buffer("pe", rearrange(pe, "t d -> 1 t d"))

    def forward(self, x):                             # x: [B T d_model]
        x = x + self.pe[:, : x.size(1)]              # broadcast-add position info
        return self.dropout(x)


# ── 2. Multi-Head Attention ───────────────────────────────────────────────────

class MultiHeadAttention(nn.Module):
    """
    The core transformer mechanism: tokens communicate with each other.

    We run h attention heads in parallel, each with its own projections.
    Different heads can specialise: e.g., one tracks the immediately previous
    token, another links nouns to verbs, another captures long-range syntax.

    Single-head attention (one head shown for clarity):
      scores  = (Q @ Kᵀ) / √d_head   ← dot product, scaled to prevent saturation
      weights = softmax(scores)        ← each row sums to 1 (probability dist.)
      output  = weights @ V            ← weighted aggregation of value vectors

    Multi-head: split d_model into h chunks, run the above independently,
    then concatenate and project back to d_model with W_O.

    Causal mask: position i may only attend to positions ≤ i.  The upper
    triangle of the score matrix is set to −∞ before softmax so those
    weights become 0 — the model can never look at future tokens.
    """

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.n_heads = config.n_heads
        self.d_head  = config.d_head
        self.d_model = config.d_model
        # scale = 1/sqrt(d_head): raw dot products grow in magnitude with d_head,
        # pushing softmax into flat regions where all gradients are near-zero.
        # Dividing by sqrt(d_head) keeps the variance of scores ≈ 1 regardless of d_head.
        self.scale   = math.sqrt(self.d_head)

        # Four projection matrices, all [d_model → d_model], no bias (standard in modern LLMs).
        # W_Q, W_K, W_V project the residual stream into query / key / value spaces.
        # W_O ("output") projects the concatenated head outputs back into the residual stream.
        self.W_Q = nn.Linear(config.d_model, config.d_model, bias=False)  # query projection
        self.W_K = nn.Linear(config.d_model, config.d_model, bias=False)  # key   projection
        self.W_V = nn.Linear(config.d_model, config.d_model, bias=False)  # value projection
        self.W_O = nn.Linear(config.d_model, config.d_model, bias=False)  # mixes head outputs

        self.attn_drop  = nn.Dropout(config.dropout)  # randomly zeros attention edges (regularisation)
        self.resid_drop = nn.Dropout(config.dropout)  # randomly zeros output before residual add

    def forward(self, x, mask=None):
        # x: [B T d_model]  — the (layer-normalised) residual stream for this sublayer

        # ── Project and split into heads ──────────────────────────────────────
        # W_Q(x): standard linear, [B T d_model] → [B T d_model]
        # rearrange: d_model = h * d_head, so '(h d)' means "this combined dim splits into h and d"
        #   b = batch,  t = token position,  h = head index,  d = per-head dimension
        # Result shape: [B h T d]  — each head gets its own slice of the projection
        Q = rearrange(self.W_Q(x), "b t (h d) -> b h t d", h=self.n_heads)
        K = rearrange(self.W_K(x), "b t (h d) -> b h t d", h=self.n_heads)
        V = rearrange(self.W_V(x), "b t (h d) -> b h t d", h=self.n_heads)
        # Q = "what am I looking for?"   K = "what do I offer?"   V = "what I send if selected"

        # ── Scaled dot-product attention ──────────────────────────────────────
        # einsum "b h t d, b h s d -> b h t s":
        #   for every (batch b, head h, query-pos t, key-pos s):
        #     score[t,s] = Σ_d  Q[t,d] * K[s,d]      ← dot product over the head dim d
        # 't' queries each 's', 'd' is summed (contracted). Result: [B h T T]
        scores = torch.einsum("b h t d, b h s d -> b h t s", Q, K) / self.scale

        # causal_mask is lower-triangular: 1 on/below diagonal, 0 above (future positions)
        # mask == 0 → future → fill score with -inf → softmax outputs exactly 0 there
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))

        # Softmax over the key/source axis (s, dim=-1):
        # converts scores into a probability distribution — each row sums to 1.
        # attn_weights[b, h, t, s] = "how much does position t attend to position s?"
        attn_weights = F.softmax(scores, dim=-1)   # [B h T T]
        attn_weights = self.attn_drop(attn_weights)  # randomly zero some edges (regularisation)

        # ── Weighted aggregation of values ────────────────────────────────────
        # einsum "b h t s, b h s d -> b h t d":
        #   for every (b, h, t, d): out[t,d] = Σ_s  attn[t,s] * V[s,d]
        # Each query position gathers a weighted mix of value vectors from attended positions
        out = torch.einsum("b h t s, b h s d -> b h t d", attn_weights, V)

        # Merge heads: inverse of the earlier split — [B h T d] → [B T (h*d)] = [B T d_model]
        out = rearrange(out, "b h t d -> b t (h d)")
        # W_O projects concatenated heads → d_model, allowing cross-head interaction
        out = self.resid_drop(self.W_O(out))  # drop before adding to residual stream

        # .detach(): we return weights for visualisation only — no gradients needed through them
        return out, attn_weights.detach()


# ── 3. Feed-Forward Network ───────────────────────────────────────────────────

class FeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network applied independently at each token.

    Attention handles *routing* — deciding where information comes from.
    The FFN handles *computation* — transforming that information.
    Research suggests FFN layers act as key-value memories, storing factual
    associations learned during training.

    Structure: Linear(d_model → d_ff) → GELU → Linear(d_ff → d_model) → Dropout
    Hidden dim d_ff = 4 × d_model is conventional and works well empirically.
    GELU is smoother than ReLU and performs better in transformer settings.
    """

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.d_model, config.d_ff),
            nn.GELU(),
            nn.Linear(config.d_ff, config.d_model),
            nn.Dropout(config.dropout),
        )

    def forward(self, x):
        # Position-wise: the exact same MLP runs independently on every token position.
        # There is NO interaction between positions here — that is exclusively attention's job.
        return self.net(x)    # [B T d_model] → expand to d_ff → GELU → compress → [B T d_model]


# ── 4. Transformer Block ──────────────────────────────────────────────────────

class TransformerBlock(nn.Module):
    """
    One complete transformer layer = Attention + FeedForward, each wrapped
    in a residual connection and preceded by LayerNorm (pre-norm variant).

    Residual connections are critical for two reasons:
      1. Gradient highway: backprop flows directly through + without vanishing.
      2. Residual stream: the tensor `h` is never destroyed — sublayers only
         *add* their contribution, making each layer's effect decomposable.

    Pre-norm (LayerNorm before sublayer) is more training-stable than the
    original post-norm used in "Attention is All You Need".

    Information flow per block:
      h  →  LN  →  MultiHeadAttention  →  (delta_attn)  →  h + delta_attn
         →  LN  →  FeedForward         →  (delta_ffn)   →  h + delta_ffn
    """

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.ln1  = nn.LayerNorm(config.d_model)   # normalise before attention
        self.attn = MultiHeadAttention(config)
        self.ln2  = nn.LayerNorm(config.d_model)   # normalise before FFN
        self.ffn  = FeedForward(config)

    def forward(self, x, mask=None):
        # PRE-NORM pattern: LayerNorm is applied BEFORE the sublayer, not after.
        # LayerNorm rescales each [d_model] vector to mean≈0, std≈1 across the d_model dim,
        # keeping activations in a stable range regardless of how large the residual stream grows.

        # Attention sublayer: normalise → attend → compute delta → add back to stream
        attn_out, attn_weights = self.attn(self.ln1(x), mask)
        x = x + attn_out   # residual add: x accumulates information; original signal is never lost

        # FFN sublayer: same pattern — normalise → transform → add back to stream
        x = x + self.ffn(self.ln2(x))

        return x, attn_weights


# ── 5. Full Language Model ────────────────────────────────────────────────────

class TransformerLM(nn.Module):
    """
    Decoder-only Transformer language model for next-token prediction.

    Given a sequence of token ids [t_0, t_1, …, t_{T-1}], the model outputs
    logits [l_0, l_1, …, l_{T-1}] where logit l_i predicts token t_{i+1}.
    Training loss = cross-entropy averaged over all positions.

    Weight tying: the unembedding matrix is shared with the token embedding.
    This halves the parameter count in the embedding layer and often improves
    performance — the model must represent tokens consistently in both directions.
    """

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.config = config

        # ── Input representation ──────────────────────────────────────────────
        self.token_emb = TokenEmbedding(config)
        self.pos_enc   = PositionalEncoding(config)

        # ── Transformer layers ────────────────────────────────────────────────
        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layers)]
        )

        # ── Output head ───────────────────────────────────────────────────────
        self.ln_final = nn.LayerNorm(config.d_model)
        self.unembed  = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Weight tying: share embedding ↔ unembedding matrix
        self.unembed.weight = self.token_emb.embedding.weight

        # causal_mask[t, s] = 1 if s <= t (position t may attend to s), else 0.
        # Shape [1 1 T T]: the two leading size-1 dims broadcast over batch B and heads h
        # when multiplied against attention scores of shape [B h T T].
        mask = torch.tril(torch.ones(config.seq_len, config.seq_len))
        self.register_buffer("causal_mask", rearrange(mask, "t s -> 1 1 t s"))

        # self.apply walks every submodule recursively and calls _init_weights on each.
        # Must be LAST in __init__ so all submodules are already registered before it runs.
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        """
        GPT-style weight initialisation applied to every submodule via self.apply().
        std=0.02: small enough that activations don't explode when passing through many layers.
        LayerNorm init (weight=1, bias=0) is the identity transform — a neutral starting point
        that lets the network learn to rescale and shift from scratch.
        """
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)    # zero bias → no initial offset
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)   # scale  = 1 at init (pass-through)
            nn.init.zeros_(module.bias)    # shift  = 0 at init (no offset)

    def forward(self, x):
        """
        x: [B T]  int64 token ids
        Returns:
          logits:       [B T vocab_size]  — one unnormalised score vector per token position
          attn_weights: list of [B h T T] per layer — save these for mech-interp inspection
        """
        _, T = x.shape   # _ discards B (unused here); T = actual sequence length this call
        assert T <= self.config.seq_len, (
            f"Input length {T} exceeds configured seq_len {self.config.seq_len}"
        )

        # Step 1: embed token ids into vectors, then add sinusoidal position info.
        # This is where the residual stream h is born: [B T d_model].
        h = self.pos_enc(self.token_emb(x))

        # Step 2: crop the pre-built causal mask to the actual length T.
        # T may be shorter than max seq_len (e.g. during generation with a short prompt).
        mask = self.causal_mask[:, :, :T, :T]   # [1 1 T T] — broadcasts over [B h T T]

        # Step 3: run h through every transformer block in sequence.
        # Each block reads from h, computes a delta, and writes it back (residual stream).
        all_attn_weights = []
        for block in self.blocks:
            h, attn_w = block(h, mask)
            all_attn_weights.append(attn_w)   # [B h T T] — one matrix per layer, for visualisation

        # Step 4: final LayerNorm stabilises the residual stream, then unembed to vocab scores.
        # unembed shares weights with token_emb (weight tying): [B T d_model] → [B T vocab_size]
        logits = self.unembed(self.ln_final(h))

        return logits, all_attn_weights

    @torch.no_grad()   # disables gradient tracking — no backward pass at inference time
    def generate(self, idx, max_new_tokens: int, temperature: float = 1.0, top_k: int = None):
        """
        Autoregressively sample `max_new_tokens` tokens appended to context `idx`.

        temperature > 1  → softer distribution   (more surprising / random output)
        temperature < 1  → sharper distribution  (more repetitive / deterministic output)
        top_k = None     → sample from the full vocabulary
        top_k = 40       → sample only from the 40 most probable tokens (reduces incoherence)
        """
        self.eval()   # disable dropout — generation should be stable, not randomly different each call
        for _ in range(max_new_tokens):
            # Slide the context window: the model handles at most seq_len tokens at once.
            # If idx grows longer, we discard the oldest tokens.
            idx_cond = idx[:, -self.config.seq_len:]
            logits, _ = self(idx_cond)

            # logits[:, t, :] predicts the token AFTER position t.
            # We only care about position T-1 (the last one) because that predicts the NEXT token.
            # All earlier positions predicted tokens we already have — we don't need those logits.
            logits = logits[:, -1, :] / temperature   # [B vocab_size];  /temp adjusts sharpness

            if top_k is not None:
                # Keep only the k largest logits; set everything else to -inf.
                # After softmax, -inf → 0 probability, so those tokens are never sampled.
                topk_vals, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < topk_vals[:, -1:]] = float("-inf")

            probs      = F.softmax(logits, dim=-1)              # convert logits to probabilities
            next_token = torch.multinomial(probs, num_samples=1) # sample — NOT argmax, to keep diversity
            idx        = torch.cat([idx, next_token], dim=1)    # append and loop

        return idx   # [B  original_length + max_new_tokens]

    def count_parameters(self) -> int:
        """Total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

