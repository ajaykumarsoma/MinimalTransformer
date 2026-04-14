# MinimalTransformer — Mechanistic Interpretability Lab

A **decoder-only Transformer built from scratch** for mechanistic interpretability (MI) research.
Every design decision prioritises transparency and inspectability over scale.

---

## Why This Project

Most MI research starts from large pre-trained models (GPT-2, Llama) — useful but opaque by default.
This project takes the opposite approach: **train a small, fully transparent model and understand it completely**.

- **800K parameters** — small enough to inspect every weight matrix by hand
- **Character-level tokenization** — no sub-word magic; every token is a single character
- **Full training transparency** — you control every hyperparameter and see every gradient
- **Built for inspection** — attention patterns, residual stream decomposition, and logit lens all included
- **Trained in 23 minutes** on an M4 MacBook (MPS backend), achieving **perplexity 4.25** on Shakespeare

---

## Architecture

Decoder-only Transformer (GPT-style, pre-LayerNorm variant):

```
Token IDs  →  TokenEmbedding  →  PositionalEncoding
           →  [TransformerBlock × 4]
                 ├─ LayerNorm → MultiHeadAttention → residual add
                 └─ LayerNorm → FeedForward        → residual add
           →  LayerNorm  →  Unembed (weight-tied)  →  logits
```

| Hyperparameter | Value | Why |
|---|---|---|
| `vocab_size` | 65 | Character-level Shakespeare (a–z, A–Z, digits, punctuation) |
| `seq_len` | 128 | Context window; attention is O(T²) so 128 is the sweet spot |
| `d_model` | 128 | Residual stream width — small enough to inspect by hand |
| `n_heads` | 4 | 4 parallel attention heads, each with d_head = 32 |
| `n_layers` | 4 | 4 stacked transformer blocks |
| `d_ff` | 512 | Feed-forward hidden dim (4 × d_model, conventional) |
| `dropout` | 0.1 | Standard regularisation |
| **Total params** | **~800K** | 155× smaller than GPT-2 Small |

---

## Key MI-Aligned Implementation Choices

### einops + einsum throughout `model.py`
```python
# Standard PyTorch (opaque)
W_Q(x).view(B, T, H, DH).transpose(1, 2)

# This project (self-documenting)
rearrange(self.W_Q(x), "b t (h d) -> b h t d", h=self.n_heads)
```

```python
# Attention scores: 't'=query, 's'=key, 'd'=head dim (contracted)
scores = torch.einsum("b h t d, b h s d -> b h t s", Q, K) / self.scale
```

The einsum string IS the documentation. When decomposing circuits later, the explicit axis names tell you exactly what to index into.

### Residual Stream Mental Model
Nothing is ever overwritten — every sublayer only **adds** a delta to the stream:
```python
x = x + attn_out    # attention contribution
x = x + self.ffn(self.ln2(x))   # FFN contribution
```
This makes per-component attribution straightforward.

### Causal Mask as a Registered Buffer
```python
mask = torch.tril(torch.ones(seq_len, seq_len))
self.register_buffer("causal_mask", rearrange(mask, "t s -> 1 1 t s"))
```
Shape `[1, 1, T, T]` broadcasts over `[B, H, T, T]` — no runtime construction per forward pass.

---

## Training Results

Trained on **Tiny Shakespeare** (1.1M characters) with AdamW + cosine annealing:

| Metric | Value |
|---|---|
| Training time | ~23 minutes on M4 MacBook (MPS) |
| Best val loss | **1.447** (cross-entropy) |
| **Perplexity** | **4.25** |
| Baseline (random) | 65.0 (uniform over 65 chars) |
| Best epoch | 20 / 20 (still improving — not overfit) |

**Perplexity 4.25** means the model has narrowed each character prediction to ~4 plausible options, capturing word patterns, punctuation, and dialogue structure from Shakespeare.

### Loss Curve

![Training Loss Curve](plots/loss_curve.png)

Both train and val loss decrease steadily across all 20 epochs with no divergence — the model generalises well. The right axis shows perplexity dropping from ~65 (random) to ~4.25.

### Training Configuration
```
batch_size      = 64      # 64 × 128 = 8,192 tokens per step
n_epochs        = 20      # 20 epochs × ~69s = 23 min total
learning_rate   = 3e-4    # AdamW ("Karpathy's constant")
weight_decay    = 0.01
grad_clip       = 1.0
max_train_steps = 400     # cap per epoch — samples random 400-batch subset each epoch
max_val_steps   = 100
scheduler       = CosineAnnealingLR (LR → LR/10 over 20 epochs)
```

### Attention Patterns (Layer 0 — after 20 epochs of training)

![Attention Layer 0](plots/attention_layer0.png)

Each panel is one attention head. Reading the heatmap: **row = query token** (the one doing the looking), **column = key token** (the one being looked at), **brightness = attention weight**.

Notable patterns to look for:
- **Lower-triangular structure** — the causal mask working correctly; no head can see future tokens
- **Diagonal stripes** — heads that attend to the immediately previous character (a learned induction-like pattern)
- **Head specialisation** — by epoch 20 each head has developed a distinct strategy; no two heads look identical

<details>
<summary>📊 All 4 layers (click to expand)</summary>

**Layer 1**
![Attention Layer 1](plots/attention_layer1.png)

**Layer 2**
![Attention Layer 2](plots/attention_layer2.png)

**Layer 3 (final)**
![Attention Layer 3](plots/attention_layer3.png)

</details>

---

## Project Structure

```
MinimalTransformer/
├── model.py                         # Transformer (einops + einsum, 400 lines of explanatory comments)
├── config.py                        # All hyperparameters in one dataclass
├── train.py                         # AdamW + cosine annealing training loop
├── data.py                          # Character tokenizer + DataLoader
├── visualize.py                     # Loss curves + attention heatmap plots
├── app.py                           # Flask web chat interface (port 5001)
├── templates/
│   └── chat.html                    # Chat UI: temperature / top-k / max-tokens sliders
├── data/
│   └── shakespeare.txt              # Tiny Shakespeare corpus (1.1M chars)
├── einops_einsum_lab.ipynb          # 48-cell practice notebook (ARENA-aligned)
├── training_guide.html              # Deep-dive guide: theory + parameter rationale
└── arena_einops_einsum_study_guide_print.html   # Reference: einops/einsum for MI
```

---

## Quickstart

### 1. Install
```bash
git clone https://github.com/ajaykumarsoma/MinimalTransformer.git
cd MinimalTransformer
python -m venv venv && source venv/bin/activate
pip install torch einops flask matplotlib
```

### 2. Train
```bash
python train.py
# Runs 20 epochs (~23 min on M4 MPS, ~45 min on CPU)
# Saves best checkpoint to checkpoints/best_model.pt
# Saves loss curve and attention heatmaps to plots/
```

### 3. Chat with the trained model
```bash
python app.py
# Open http://localhost:5001
```
UI features: quick-prompt chips (ROMEO:, HAMLET:, …), temperature slider, top-k slider, max-tokens slider.

### 4. Explore the practice notebook
```bash
jupyter notebook einops_einsum_lab.ipynb
```

---

## Mechanistic Interpretability Lab Notebook

`einops_einsum_lab.ipynb` is a 48-cell hands-on notebook covering:

| Part | Content |
|---|---|
| 1–2 | Einsum notation: dot products, outer products, batch matmul — with shape assertions |
| 3 | Einops: `rearrange`, `reduce`, `repeat` — including the head-split pattern |
| 4 | Side-by-side: raw PyTorch `.view().transpose()` vs einops+einsum |
| 5 | **MI applications**: full attention forward pass, residual stream decomposition, mean ablation |
| 6 | Advanced: Vision Transformer patching, Grouped Query Attention (GQA) |
| 7 | **Full MI examples**: induction head scoring, logit lens, direct logit attribution (DLA) |
| 8 | Exercises with solutions: bilinear form, head rearrangement, E-U round-trip, head ablation |

All cells execute cleanly and print tensor shapes at every step.

---

## Documentation

- **`training_guide.html`** — 10-section guide: philosophy, training loop anatomy, batch size theory, AdamW + cosine annealing, regularisation, M4/MPS hardware notes, step caps
- **`arena_einops_einsum_study_guide_print.html`** — comprehensive einsum/einops reference (ARENA-aligned, updated March 2026)

---

## Generating Text

```python
import torch
from config import TransformerConfig
from model  import TransformerLM
from data   import CharTokenizer

cfg   = TransformerConfig()
model = TransformerLM(cfg)
ckpt  = torch.load("checkpoints/best_model.pt", map_location="cpu", weights_only=False)
model.load_state_dict(ckpt["model_state"])
model.eval()

# CharTokenizer takes the raw corpus text, not a file path
text = open("data/shakespeare.txt", encoding="utf-8").read()
tok  = CharTokenizer(text)

prompt = torch.tensor([tok.encode("ROMEO:")], dtype=torch.long)
output = model.generate(prompt, max_new_tokens=200, temperature=0.8, top_k=40)
print(tok.decode(output[0].tolist()))
```

---

## Concepts Demonstrated

| Concept | Where | Note |
|---|---|---|
| Residual stream decomposition | `model.py` — every sublayer uses `x = x + delta` | Implemented in the model |
| Causal self-attention with masking | `MultiHeadAttention.forward` | Implemented in the model |
| Weight tying (embedding ↔ unembed) | `TransformerLM.__init__` | Implemented in the model |
| Attention head visualisation | `visualize.py`, plots in README | Real weights, trained model |
| Logit lens | `einops_einsum_lab.ipynb` §7.2 | Notebook exercise with synthetic tensors |
| Direct logit attribution (DLA) | `einops_einsum_lab.ipynb` §7.3 | Notebook exercise with synthetic tensors |
| Mean ablation / activation patching | `einops_einsum_lab.ipynb` §5.3 | Notebook exercise with synthetic tensors |
| Induction head detection | `einops_einsum_lab.ipynb` §7.1 | Applied to real GPT-2 weights in [GPT2CircuitAnalysis](https://github.com/ajaykumarsoma/GPT2CircuitAnalysis) |

---

## Limitations

- **Context window of 128 tokens** — the model cannot attend beyond 128 characters, limiting coherence in longer generations
- **Character-level tokenisation** — perplexity is not directly comparable to word-level or BPE-tokenised models; 4.25 nats/char ≈ 65 possible characters, not 50,000 word-pieces
- **Small dataset** — Tiny Shakespeare is ~1.1M characters, which is tiny by modern standards; the model memorises some phrases
- **Notebook MI techniques use synthetic data** — logit lens, DLA, and activation patching in `einops_einsum_lab.ipynb` are implemented against randomly initialised tensors to demonstrate the mechanics, not yet wired to the trained checkpoint. That extension is the intended next step.

---

## References

- Vaswani et al. (2017) — [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) — Jay Alammar
- [ARENA Curriculum](https://arena-uk.streamlit.app/) — mechanistic interpretability track
- [TransformerLens](https://github.com/neelnanda-io/TransformerLens) — Neel Nanda
- [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html) — Elhage et al., Anthropic
- Rocktäschel (2018) — [Einsum is All you Need](https://rockt.ai/2018/04/30/einsum)

---

*Built for understanding, not benchmarks. Every line is written to be read.*
