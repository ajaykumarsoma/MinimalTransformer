"""
config.py — Hyperparameter configuration for the minimal transformer.

All model and training settings live here so experiments are easy to
reproduce and modify for mechanistic interpretability research.
"""
from dataclasses import dataclass
import torch


@dataclass
class TransformerConfig:
    """
    Single source of truth for all hyperparameters.
    Sized for educational clarity and M4 MacBook with MPS acceleration.
    """

    # ── Vocabulary & Sequence ────────────────────────────────────────────────
    vocab_size: int = 65    # character-level: ~65 unique chars in Shakespeare
    seq_len:    int = 128   # context window (tokens the model sees per step)

    # ── Architecture ─────────────────────────────────────────────────────────
    d_model:  int   = 128   # residual stream width (embedding dimension)
    n_heads:  int   = 4     # parallel attention heads (d_head = d_model // n_heads = 32)
    n_layers: int   = 4     # number of stacked transformer blocks
    d_ff:     int   = 512   # feed-forward hidden dim (4 × d_model is conventional)
    dropout:  float = 0.1   # dropout probability for regularisation

    # ── Training ─────────────────────────────────────────────────────────────
    batch_size:    int   = 64     # sequences per gradient step
    n_epochs:      int   = 20     # full passes over the training data
    learning_rate: float = 3e-4   # Adam LR (Karpathy's "not-too-bad" default)
    weight_decay:  float = 0.01   # L2 regularisation on weights
    grad_clip:     float = 1.0    # max gradient norm (prevents explosions)

    # ── Hardware ─────────────────────────────────────────────────────────────
    device: str = "mps"    # "mps" for Apple Silicon | "cuda" | "cpu" fallback

    # ── Step caps (keeps each epoch short without shrinking the dataset) ──────
    max_train_steps: int = 400   # train steps/epoch  → ~64s on M4 MPS
    max_val_steps:   int = 100   # val   steps/epoch  →  ~5s on M4 MPS
    # 20 epochs × ~69s ≈ 23 min total — well within a 30-min budget

    # ── Logging ──────────────────────────────────────────────────────────────
    log_interval: int = 50          # print step metrics every N batches
    save_dir:     str = "checkpoints"

    def __post_init__(self):
        assert self.d_model % self.n_heads == 0, (
            f"d_model ({self.d_model}) must be divisible by "
            f"n_heads ({self.n_heads})"
        )
        # Derived: dimension processed by each attention head
        self.d_head = self.d_model // self.n_heads

        # Auto-fallback if MPS is not available on this machine
        if self.device == "mps" and not torch.backends.mps.is_available():
            print("⚠️  MPS not available — falling back to CPU.")
            self.device = "cpu"

        print(
            f"✅ Config ready | device={self.device} | "
            f"params≈{self._param_estimate():,}"
        )

    def _param_estimate(self) -> int:
        """Rough parameter count before building the model (sanity check)."""
        embed = self.vocab_size * self.d_model
        attn  = self.n_layers * 4 * self.d_model * self.d_model  # W_Q, K, V, O
        ff    = self.n_layers * 2 * self.d_model * self.d_ff      # two linear layers
        return embed + attn + ff
