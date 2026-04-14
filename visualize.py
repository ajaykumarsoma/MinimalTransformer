"""
visualize.py — Plotting utilities for training monitoring and model inspection.

All plots use the Agg backend (no display window required) and are saved to
disk, so they work equally well in terminals, SSH sessions, and Jupyter.

Key plots for mechanistic interpretability:
  1. Training loss curve  — did the model converge?  how does val track train?
  2. Attention heatmaps   — what tokens does each head attend to?
  3. Sample generation    — qualitative check that the model learned language.
"""
import os
import math

import matplotlib
matplotlib.use("Agg")           # non-interactive backend; safe everywhere
import matplotlib.pyplot as plt

import torch

PLOT_DIR = "plots"
os.makedirs(PLOT_DIR, exist_ok=True)


# ── 1. Training curves ────────────────────────────────────────────────────────

def plot_loss_curve(train_losses: list, val_losses: list, save: bool = True):
    """
    Cross-entropy loss (left axis) and perplexity (right axis) vs epoch.
    Perplexity = e^loss — the effective vocabulary size the model is
    confused between at each step.  Lower is better.
    """
    epochs = range(1, len(train_losses) + 1)
    fig, ax1 = plt.subplots(figsize=(9, 5))

    ax1.plot(epochs, train_losses, "b-o", markersize=4, label="Train loss")
    ax1.plot(epochs, val_losses,   "r-o", markersize=4, label="Val   loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-entropy loss")
    ax1.legend(loc="upper right")
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(epochs, [math.exp(min(l, 20)) for l in train_losses], "b--", alpha=0.35)
    ax2.plot(epochs, [math.exp(min(l, 20)) for l in val_losses],   "r--", alpha=0.35)
    ax2.set_ylabel("Perplexity", color="grey")

    plt.title("Training Progress")
    plt.tight_layout()
    if save:
        path = os.path.join(PLOT_DIR, "loss_curve.png")
        plt.savefig(path, dpi=150)
        print(f"  📊 Loss curve → {path}")
    plt.close()


# ── 2. Attention heatmaps ─────────────────────────────────────────────────────

def plot_attention_heatmaps(
    attn_weights,           # list of [B, n_heads, T, T] — one tensor per layer
    tokens: list[str],      # token strings for axis labels
    layer:  int  = 0,
    save:   bool = True,
):
    """
    Visualise all attention heads for one transformer layer.

    Reading the heatmap:
      Row i   = query position (the token doing the attending)
      Col j   = key   position (the token being attended to)
      Brighter = higher attention weight
      Lower-triangular pattern is expected because of the causal mask.

    Each head specialises over training: one might track the previous
    character, another might link verbs to their subjects, etc.
    """
    weights = attn_weights[layer][0].cpu().numpy()   # [n_heads, T, T]
    n_heads, T_full, _ = weights.shape
    T = min(len(tokens), T_full)

    cols = min(n_heads, 4)
    rows = math.ceil(n_heads / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.5, rows * 3.2))
    axes = axes.flatten() if n_heads > 1 else [axes]

    for h in range(n_heads):
        ax = axes[h]
        im = ax.imshow(weights[h, :T, :T], cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax.set_title(f"Head {h}", fontsize=9)
        labels = [t[:6] for t in tokens[:T]]      # truncate long tokens
        ax.set_xticks(range(T)); ax.set_xticklabels(labels, rotation=90, fontsize=6)
        ax.set_yticks(range(T)); ax.set_yticklabels(labels, fontsize=6)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    for i in range(n_heads, len(axes)):
        axes[i].set_visible(False)

    plt.suptitle(f"Attention Patterns — Layer {layer}", fontsize=11)
    plt.tight_layout()
    if save:
        path = os.path.join(PLOT_DIR, f"attention_layer{layer}.png")
        plt.savefig(path, dpi=150)
        print(f"  🗺️  Attention map (layer {layer}) → {path}")
    plt.close()


# ── 3. Sample generation ──────────────────────────────────────────────────────

def print_sample(model, tokenizer, config, prompt: str = "ROMEO:", n_tokens: int = 200):
    """
    Generate text autoregressively from a prompt and print it.
    A qualitative sanity check: if the model has learned, output should
    look vaguely Shakespeare-ish even after just a few epochs.
    """
    model.eval()
    ids = torch.tensor(
        [tokenizer.encode(prompt)], dtype=torch.long
    ).to(config.device)

    with torch.no_grad():
        generated = model.generate(ids, max_new_tokens=n_tokens, temperature=0.8, top_k=40)

    text = tokenizer.decode(generated[0].tolist())
    print(f"\n{'─' * 60}")
    print(f"📝  Prompt: {prompt!r}")
    print(f"{'─' * 60}")
    print(text)
    print(f"{'─' * 60}\n")
