"""
data.py — Data loading and tokenisation for character-level language modelling.

We use the Tiny Shakespeare dataset (~1 MB) as a simple, self-contained corpus.
Character-level tokenisation means every unique character is one token — no
sub-word vocabulary needed, which keeps things maximally transparent and is
great for mechanistic interpretability experiments.
"""
import os
import urllib.request

import torch
from torch.utils.data import Dataset, DataLoader, random_split

from config import TransformerConfig


# ── Corpus download ───────────────────────────────────────────────────────────

DATA_URL  = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/"
    "master/data/tinyshakespeare/input.txt"
)
DATA_PATH = "data/shakespeare.txt"


def download_corpus() -> str:
    """Download Tiny Shakespeare if not already cached; return raw text."""
    os.makedirs("data", exist_ok=True)
    if not os.path.exists(DATA_PATH):
        print(f"📥 Downloading Tiny Shakespeare → {DATA_PATH} …")
        urllib.request.urlretrieve(DATA_URL, DATA_PATH)
        print("   Done.")
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        return f.read()


# ── Tokeniser ─────────────────────────────────────────────────────────────────

class CharTokenizer:
    """
    Minimal character-level tokeniser.

    Maps each unique character in the corpus to an integer id and back.
    Fully transparent — no BPE or sub-word magic — ideal for understanding
    exactly what the model sees.
    """

    def __init__(self, text: str):
        chars = sorted(set(text))
        self.vocab_size = len(chars)
        self.stoi = {ch: i for i, ch in enumerate(chars)}   # char  → int
        self.itos = {i: ch for i, ch in enumerate(chars)}   # int   → char

    def encode(self, text: str) -> list[int]:
        return [self.stoi[ch] for ch in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] for i in ids)


# ── Dataset ───────────────────────────────────────────────────────────────────

class TokenDataset(Dataset):
    """
    Sliding-window dataset over a flat token sequence.

    Each item is (input_ids, target_ids) where target_ids = input_ids
    shifted left by 1.  The model learns: given tokens 0..T-1, predict
    tokens 1..T.  This is the standard autoregressive language modelling
    objective (next-token prediction).
    """

    def __init__(self, tokens: torch.Tensor, seq_len: int):
        self.tokens  = tokens
        self.seq_len = seq_len

    def __len__(self):
        # Every starting index that fits a complete window + 1 target token
        return len(self.tokens) - self.seq_len

    def __getitem__(self, idx):
        chunk = self.tokens[idx : idx + self.seq_len + 1]
        x = chunk[:-1]   # input:  positions 0 .. seq_len-1
        y = chunk[1:]    # target: positions 1 .. seq_len
        return x, y


# ── Public helper ─────────────────────────────────────────────────────────────

def get_dataloaders(config: TransformerConfig):
    """
    Download → tokenise → 90/10 split → return train & val DataLoaders
    plus the tokeniser (needed for encoding prompts and decoding outputs).
    """
    text      = download_corpus()
    tokenizer = CharTokenizer(text)

    # Patch config so model vocab_size matches the actual corpus
    config.vocab_size = tokenizer.vocab_size

    tokens  = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    dataset = TokenDataset(tokens, config.seq_len)

    n_train = int(0.9 * len(dataset))
    n_val   = len(dataset) - n_train
    train_ds, val_ds = random_split(
        dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(42),
    )

    train_loader = DataLoader(
        train_ds, batch_size=config.batch_size,
        shuffle=True, pin_memory=False, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=config.batch_size,
        shuffle=False, pin_memory=False, drop_last=True,
    )

    print(
        f"📚 Corpus: {len(text):,} chars | vocab: {tokenizer.vocab_size} | "
        f"train batches: {len(train_loader)} | val batches: {len(val_loader)}"
    )
    return train_loader, val_loader, tokenizer
