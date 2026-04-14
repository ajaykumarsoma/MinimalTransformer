"""
train.py — Training loop for the minimal transformer language model.

What happens in one training step:
  1. Forward pass  : model(x) computes logits [B, T, vocab_size]
  2. Loss          : cross_entropy(logits, targets) = mean negative log-likelihood
  3. Backward pass : PyTorch auto-differentiates and fills .grad on all parameters
  4. Grad clipping : cap gradient norm so no single update is catastrophically large
  5. Optimiser step: Adam uses gradients (+ momentum) to update weights
  6. Scheduler step: cosine annealing gradually reduces the learning rate

Run:
  cd MinimalTransformer && python train.py
"""
import os
import time
import math

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from config    import TransformerConfig
from model     import TransformerLM
from data      import get_dataloaders
from visualize import plot_loss_curve, plot_attention_heatmaps, print_sample


# ── Loss helper ───────────────────────────────────────────────────────────────

def compute_loss(logits, targets):
    """
    Cross-entropy loss for next-token prediction.

    logits:  [B, T, vocab_size] — raw (unnormalised) model outputs
    targets: [B, T]             — ground-truth next tokens

    Reshape to [B*T, vocab_size] because F.cross_entropy expects 2-D input.
    Internally: log_softmax(logits) then negative log-prob at the target index.
    """
    B, T, V = logits.shape
    return F.cross_entropy(logits.view(B * T, V), targets.view(B * T))


# ── Epoch runner ──────────────────────────────────────────────────────────────

def run_epoch(model, loader, optimizer, config, train: bool = True):
    """Run one capped pass over `loader`; return average loss."""
    model.train(train)
    total_loss, n_batches = 0.0, 0
    device    = config.device
    max_steps = config.max_train_steps if train else config.max_val_steps

    with torch.set_grad_enabled(train):
        for step, (x, y) in enumerate(loader):
            if step >= max_steps:
                break
            x, y = x.to(device), y.to(device)

            logits, _ = model(x)
            loss      = compute_loss(logits, y)

            if train:
                optimizer.zero_grad()
                loss.backward()
                # Clip gradients: prevents the "exploding gradient" instability
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
                optimizer.step()

            total_loss += loss.item()
            n_batches  += 1

            if train and step % config.log_interval == 0:
                avg = total_loss / n_batches
                ppl = math.exp(min(avg, 20))
                print(f"    step {step:4d}/{max_steps} | "
                      f"loss {loss.item():.4f} | ppl {ppl:.1f}")

    return total_loss / n_batches


# ── Visualise attention ───────────────────────────────────────────────────────

def visualise_attention(model, val_loader, tokenizer, config, epoch):
    """Run one val batch through the model and save attention heatmaps."""
    model.eval()
    x, _ = next(iter(val_loader))
    x = x[:1].to(config.device)         # single example, shape [1, T]

    with torch.no_grad():
        _, attn_weights = model(x)

    # Decode the first 32 token positions for readable axis labels
    tokens = [tokenizer.itos[t.item()] for t in x[0, :32]]
    sliced = [w[:, :, :32, :32] for w in attn_weights]   # trim to 32 tokens

    for layer in range(config.n_layers):
        plot_attention_heatmaps(sliced, tokens, layer=layer, save=True)
    print(f"  🗺️  Attention maps saved (epoch {epoch})")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    config = TransformerConfig()
    os.makedirs(config.save_dir, exist_ok=True)

    # ── Data ──────────────────────────────────────────────────────────────────
    train_loader, val_loader, tokenizer = get_dataloaders(config)

    # ── Model ─────────────────────────────────────────────────────────────────
    model = TransformerLM(config).to(config.device)
    print(f"🤖 Model | {model.count_parameters():,} trainable parameters\n")

    # ── Optimiser + LR schedule ───────────────────────────────────────────────
    # AdamW = Adam with decoupled weight decay (better regularisation)
    optimizer = AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    # Cosine annealing: smoothly decays LR from learning_rate → learning_rate/10
    scheduler = CosineAnnealingLR(
        optimizer, T_max=config.n_epochs, eta_min=config.learning_rate / 10
    )

    train_losses, val_losses = [], []
    best_val_loss = float("inf")

    print(f"🚀 Training for {config.n_epochs} epochs …\n{'═' * 60}")

    for epoch in range(1, config.n_epochs + 1):
        t0 = time.time()

        train_loss = run_epoch(model, train_loader, optimizer, config, train=True)
        val_loss   = run_epoch(model, val_loader,   optimizer, config, train=False)
        scheduler.step()

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        elapsed   = time.time() - t0
        ppl_train = math.exp(min(train_loss, 20))
        ppl_val   = math.exp(min(val_loss,   20))
        lr_now    = scheduler.get_last_lr()[0]

        print(
            f"Epoch {epoch:2d}/{config.n_epochs} | "
            f"train {train_loss:.4f} (ppl {ppl_train:.1f}) | "
            f"val {val_loss:.4f} (ppl {ppl_val:.1f}) | "
            f"lr {lr_now:.2e} | {elapsed:.1f}s"
        )

        # Save best checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            ckpt = os.path.join(config.save_dir, "best_model.pt")
            torch.save(
                {"epoch": epoch, "model_state": model.state_dict(),
                 "val_loss": val_loss, "config": config}, ckpt
            )
            print(f"  💾 New best model saved → {ckpt}")

        # Visualise attention at epoch 5 and at the final epoch
        if epoch in {5, config.n_epochs}:
            visualise_attention(model, val_loader, tokenizer, config, epoch)

    # ── Final outputs ─────────────────────────────────────────────────────────
    plot_loss_curve(train_losses, val_losses)
    print_sample(model, tokenizer, config)

    print(
        f"\n✅ Done.  Best val loss: {best_val_loss:.4f} "
        f"(ppl {math.exp(min(best_val_loss, 20)):.1f})"
    )


if __name__ == "__main__":
    main()
