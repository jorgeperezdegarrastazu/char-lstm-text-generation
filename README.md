# Character-level text generation with an LSTM (PyTorch)

Deep Learning project of my Master's in Telecommunication Engineering (MUIT) at ETSIT, Universidad Politécnica de Madrid, for the courses *Predictive and Descriptive Learning* and *Machine Learning Lab* (2026).

A small language model that reads 100 characters of *Alice's Adventures in Wonderland* and predicts the next one. It is trained in a **self-supervised** way: the label of each window is simply the next character of the book, so no annotation is needed. After training, the same weights are used to generate text with different sampling methods.

## Model

```
Embedding(46 → 32) → LSTM(256) → Dropout(0.2) → Linear(256 → 46)
```

310,254 parameters, trained for 10 epochs on the CPU of a laptop (about 75 s per epoch) with Adam and cross-entropy loss. The training loop is written by hand in PyTorch.

## Results

The loss goes from 2.50 to 1.28 and is still going down when training stops. The model writes text with mostly correct spelling and a plausible punctuation, but without meaning:

> e pool, and the dormouse of the white rabbit was all the duchess: `while so real. `why, the knywhen the mome old, and she had been in a little paies.'

*(temperature 0.5)*

The most interesting part was comparing how the next character is chosen, with the same trained weights. To compare them I measured the fraction of 12-character blocks that appear more than once in the generated text:

| Method | Repeated blocks |
|---|---|
| Greedy (argmax) | 77.6% |
| Temperature 0.2 | 5.2% |
| Temperature 0.5, 0.8, 1.0, 1.5 | 0% |
| Top-k (k = 5) | 0% |

Greedy search is deterministic, so once it enters a cycle it never leaves it. With a high temperature the text stops repeating but stops being English too.

<p align="center"><img src="figures/textgen.png" width="85%"></p>

The full discussion is in [`reports/report_dl_analysis.pdf`](reports/report_dl_analysis.pdf) and the PyTorch side in [`reports/report_dl_code.pdf`](reports/report_dl_code.pdf).

## Files

| File | Content |
|---|---|
| `01_text_generation.py` | Data windows, model, training loop, generation with each sampling method |
| `data/alice.txt` | The book in plain text, lowercased (public domain) |
| `results_textgen.json` | Configuration, loss of every epoch and the generated texts |
| `figures/textgen.png` | Training loss and repetition per sampling method |
| `reports/` | The two reports (first drafts submitted during the course) |

## How to run

```bash
pip install -r requirements.txt
python3 01_text_generation.py
```

It takes about 13 minutes on a CPU. Seeds are fixed, so a second run gives the same training and the same texts.
