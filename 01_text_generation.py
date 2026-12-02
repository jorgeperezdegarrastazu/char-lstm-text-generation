"""
Character-level text generation with an LSTM (PyTorch).

Built on the class notebook MLLB_Pytorch_RNN_TextGeneration.ipynb. What I changed:
  - the book is downloaded as a plain .txt instead of with gdown, so the script
    runs outside Colab
  - the window slides with a stride, not one character at a time, to cut the
    training set down to something my laptop can train on the CPU
  - the three sampling methods are compared with a number (how much of the
    generated text is literally repeated) instead of only by reading it

Run:  python3 01_text_generation.py
"""
import json
import os
import re
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 0
SEQ_LENGTH = 100        # how many characters the model sees before predicting
STRIDE = 3              # the notebook uses 1; 3 gives a third of the patterns
EMBED_SIZE = 32
HIDDEN_SIZE = 256
BATCH_SIZE = 128
EPOCHS = 10

np.random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device("cpu")
R = {"config": dict(seq_length=SEQ_LENGTH, stride=STRIDE, embed=EMBED_SIZE,
                    hidden=HIDDEN_SIZE, batch=BATCH_SIZE, epochs=EPOCHS, seed=SEED)}


# ---------------------------------------------------------------------------
# 1. THE DATA: the text is its own supervision (self-supervised)
# ---------------------------------------------------------------------------
def load_text():
    text = open(os.path.join(HERE, "data", "alice.txt"), encoding="utf-8").read()
    chars = sorted(set(text))
    char_to_int = {c: i for i, c in enumerate(chars)}
    int_to_char = {i: c for i, c in enumerate(chars)}
    R["n_chars"], R["n_vocab"] = len(text), len(chars)

    # a window of SEQ_LENGTH characters, and the label is simply the next one
    X, y = [], []
    for i in range(0, len(text) - SEQ_LENGTH, STRIDE):
        X.append([char_to_int[c] for c in text[i:i + SEQ_LENGTH]])
        y.append(char_to_int[text[i + SEQ_LENGTH]])
    R["n_patterns"] = len(X)
    return (torch.tensor(X, dtype=torch.long), torch.tensor(y, dtype=torch.long),
            chars, char_to_int, int_to_char, text)


# ---------------------------------------------------------------------------
# 2. THE MODEL
# ---------------------------------------------------------------------------
class CharLSTM(nn.Module):
    def __init__(self, n_vocab):
        super().__init__()
        self.embedding = nn.Embedding(n_vocab, EMBED_SIZE)
        self.lstm = nn.LSTM(EMBED_SIZE, HIDDEN_SIZE, batch_first=True)
        self.drop = nn.Dropout(0.2)
        self.fc = nn.Linear(HIDDEN_SIZE, n_vocab)

    def forward(self, x, state=None):
        x = self.embedding(x)                # (batch, seq) -> (batch, seq, embed)
        out, state = self.lstm(x, state)
        last = out[:, -1, :]                 # only the last state is used here
        return self.fc(self.drop(last)), state   # logits, no softmax: the loss has it


# ---------------------------------------------------------------------------
# 3. GENERATION: the model gives a distribution, we choose how to read it
# ---------------------------------------------------------------------------
def sample_from_logits(logits, temperature=1.0, top_k=None):
    logits = logits / temperature            # temperature is one division
    if top_k is not None:
        kth = torch.topk(logits, top_k).values[-1]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, 1).item()


def generate(model, seed_ids, int_to_char, n=400, temperature=1.0, top_k=None, greedy=False):
    model.eval()
    pattern, out = list(seed_ids), []
    with torch.no_grad():
        for _ in range(n):
            x = torch.tensor([pattern[-SEQ_LENGTH:]], dtype=torch.long, device=device)
            logits, _ = model(x)
            logits = logits[0].cpu()
            idx = torch.argmax(logits).item() if greedy \
                else sample_from_logits(logits, temperature, top_k)
            out.append(int_to_char[idx])
            pattern.append(idx)
    return "".join(out)


def repetition(text, n=12):
    """Fraction of the n-character blocks of the text that appear more than once.
    Greedy search falls into loops, so this should be high for it and low when
    there is sampling.

    Runs of whitespace are collapsed first. Without this, a generated text that
    ends in a long run of spaces scores as highly repetitive because of the
    spaces, which is what happened the first time I ran this."""
    text = re.sub(r"\s+", " ", text)
    blocks = [text[i:i + n] for i in range(len(text) - n)]
    if not blocks:
        return 0.0
    seen, repeated = set(), 0
    for b in blocks:
        if b in seen:
            repeated += 1
        seen.add(b)
    return repeated / len(blocks)


# ---------------------------------------------------------------------------
def main():
    X, y, chars, char_to_int, int_to_char, text = load_text()
    print(f"{R['n_chars']} characters, vocabulary of {R['n_vocab']}, "
          f"{R['n_patterns']} training patterns")

    loader = DataLoader(TensorDataset(X, y), batch_size=BATCH_SIZE, shuffle=True)
    model = CharLSTM(R["n_vocab"]).to(device)
    R["parameters"] = sum(p.numel() for p in model.parameters())
    print("trainable parameters:", R["parameters"])

    criterion = nn.CrossEntropyLoss()          # includes the softmax
    optimizer = torch.optim.Adam(model.parameters())

    history, best = [], float("inf")
    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        model.train()                           # dropout on
        total, n = 0.0, 0
        for xb, yb in loader:
            optimizer.zero_grad()               # the five steps of every iteration
            logits, _ = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total += loss.item() * yb.size(0)
            n += yb.size(0)
        loss = total / n
        history.append(loss)
        flag = ""
        if loss < best:
            best = loss
            torch.save(model.state_dict(), os.path.join(HERE, "char_lstm.pt"))
            flag = "  <- checkpoint"
        print(f"epoch {epoch:2d}/{EPOCHS}  loss {loss:.4f}  ({time.time()-t0:.0f}s){flag}")
    R["history"], R["best_loss"] = [round(h, 4) for h in history], round(best, 4)

    model.load_state_dict(torch.load(os.path.join(HERE, "char_lstm.pt"), weights_only=True))

    # the same seed for every method, so the only thing that changes is how we read
    rng = np.random.default_rng(SEED)
    start = int(rng.integers(0, len(X)))
    seed_ids = X[start].tolist()
    R["seed_text"] = "".join(int_to_char[i] for i in seed_ids)

    runs = [("greedy", dict(greedy=True)),
            ("T=0.2", dict(temperature=0.2)),
            ("T=0.5", dict(temperature=0.5)),
            ("T=0.8", dict(temperature=0.8)),
            ("T=1.0", dict(temperature=1.0)),
            ("T=1.5", dict(temperature=1.5)),
            ("top-k=5", dict(temperature=1.0, top_k=5))]
    R["samples"] = {}
    print()
    for name, kw in runs:
        txt = generate(model, seed_ids, int_to_char, n=400, **kw)
        rep = repetition(txt)
        R["samples"][name] = {"repetition": round(rep, 3), "text": txt}
        print(f"{name:9s} repeated 12-char blocks: {rep:.3f}")

    # loss curve and repetition per method
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    ax[0].plot(range(1, EPOCHS + 1), history, "o-", color="#2B4C7E")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("training loss")
    ax[0].set_title("Training loss"); ax[0].grid(alpha=0.3)
    names = list(R["samples"])
    ax[1].bar(names, [R["samples"][k]["repetition"] for k in names], color="#1F6F66")
    ax[1].set_ylabel("repeated blocks")
    ax[1].set_title("How much the generated text repeats itself")
    ax[1].tick_params(axis="x", rotation=30)
    fig.tight_layout()
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    fig.savefig(os.path.join(HERE, "figures", "textgen.png"), dpi=150)
    plt.close(fig)

    with open(os.path.join(HERE, "results_textgen.json"), "w") as f:
        json.dump(R, f, indent=2)
    print("\nsaved results_textgen.json and figures/textgen.png")


if __name__ == "__main__":
    main()
