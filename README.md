# 🧠 Transformer Sentiment Analysis — From Scratch + Real Fine-Tuning Code

Two-part project built around a real infrastructure constraint rather
than around it: **Part A** is a Transformer encoder (self-attention,
positional encoding, the works) trained from scratch on the same IMDb
dataset as Project 4 — fully real, fully tested. **Part B** is correct,
verified-mechanics code for fine-tuning a genuine pretrained DistilBERT,
because the environment I built this in could not reach the servers that
host pretrained transformer weights.

## Why two parts — read this first

This project was originally scoped as "fine-tune a pretrained
DistilBERT." That turned out to be impossible in this specific
environment:

```
>>> AutoTokenizer.from_pretrained('distilbert-base-uncased')
OSError: We couldn't connect to 'https://huggingface.co' to load the
files, and couldn't find them in the cached files.
```

`huggingface.co`, where pretrained transformer weights are hosted, was
blocked at the network level in my development environment. I also tried
the alternatives: GitHub mirrors (which worked for Project 5's
MobileNetV2 weights), the old HuggingFace-on-S3 path, and Kaggle. None
of them were reachable, and neither was `pytorch.org`.

Rather than pretend the constraint away, I split the project into what I
could fully verify (Part A) and what is correct but has to run on a
machine with access to the model hub (Part B), with an exact account of
what was and wasn't tested for each.

> **Running Part B from mainland China?** Set
> `HF_ENDPOINT=https://hf-mirror.com` before running the script so the
> weights download from the mirror.

## Part A Results — the honest, unmassaged headline

| Model | Accuracy | ROC-AUC |
|---|---|---|
| TF-IDF + LogReg (Project 4) | **90.4%** | **0.966** |
| Embedding NN (Project 4) | 88.5% | 0.956 |
| **Transformer, from scratch** | **87.0%** | 0.947 |

**The from-scratch transformer came in last.** That's not a bug, and it
wasn't smoothed over or re-run with different seeds until it looked
better — it's a real, well-documented, expected property of
self-attention architectures: they have less built-in inductive bias
than simpler methods, so without either far more data or pretraining,
they often can't fully exploit their theoretical advantage. This result
is the actual point of splitting this project into two parts: it
directly demonstrates *why* pretraining matters so much specifically for
transformers, rather than just asserting it.

Precision/recall/F1 for the transformer: 90.5% / 82.7% / 86.4%.

## Two real debugging findings while building Part A

1. **Wrong learning rate, stuck at chance level.** The first version used
   Keras's default Adam learning rate (1e-3). Accuracy sat at ~50% — pure
   chance — for 2 full epochs, looking exactly like a broken model.
   Transformers are well known to be sensitive to learning rate,
   especially without pretraining's stabilizing effect on the loss
   landscape. Dropping to 1e-4 fixed it immediately — by epoch 9 on a
   test run, validation accuracy went from stuck-at-50% to 82%.
2. **Classic overfitting, caught by the numbers, not assumed.** Training
   accuracy climbed to 94% while validation peaked at epoch 5 (87.7%,
   val_loss=0.310) and then degraded for 4 straight epochs before
   `EarlyStopping(patience=4)` triggered and correctly rolled back to
   epoch 5's weights — visible directly in the loss curve below.

![Training history](screenshots/training_history.png)

## What the model actually attends to

![Attention example](screenshots/attention_example.png)

For a negative review ("...one of the worst movies... complete waste of
time..."), the word **"worst" received more than double the attention of
almost every other word**, with "waste" close behind. The mechanism is
learning something real and interpretable — it just doesn't yet have
enough training signal to convert that into a better overall accuracy
than the simpler baselines. This is the attention-based equivalent of
Project 4's word-coefficient plot and Project 5/7's Grad-CAM.

![ROC and confusion matrix](screenshots/roc_and_confusion.png)
![Baseline comparison](screenshots/baseline_comparison.png)

## Part B — what was actually verified, precisely

Being exact about this rather than vague, since the honesty of this
section is the point:

**Verified directly:**
- `transformers`, `accelerate`, and `torch` all install correctly from
  PyPI (confirmed exact versions below).
- The *current* `Trainer` API was inspected directly
  (`inspect.getsource(Trainer.__init__)`) against the installed
  `transformers==5.15.0` — and this caught a real, breaking change: the
  `tokenizer=` parameter used in countless tutorials and StackOverflow
  answers has been renamed to **`processing_class=`**. Code copied from
  older examples may warn or fail on this version.
- **The entire fine-tuning pipeline mechanics were run end-to-end for
  real** — tokenization, `Dataset` construction, `TrainingArguments`,
  `Trainer`, an actual training step with real gradient updates, and
  evaluation — using a DistilBERT with the **correct architecture but
  random (not pretrained) weights**, built from a config defined
  directly in code (no download needed), plus a real WordPiece tokenizer
  trained from scratch on a small data sample. This is not a mock or a
  stub; it is the real `transformers` training loop, actually executing.
- The custom `freeze_layers()` function (freezes embeddings + the first
  4 of 6 transformer layers, leaving the last 2 + classification head
  trainable) was verified directly against DistilBERT's real internal
  structure (`model.distilbert.transformer.layer`, confirmed to have
  exactly 6 layers) — not assumed from documentation.

**Not verified, and cannot be from here:**
- Downloading the actual pretrained DistilBERT weights and vocabulary
  (blocked, as shown above).
- Real fine-tuning results/accuracy numbers on genuine pretrained
  weights — meaningless to report without the real weights, so none are
  claimed.

The only difference between what I ran and what `finetune_distilbert.py`
does on a machine with model-hub access is that `.from_pretrained()`
succeeds there. Everything around that call was exercised for real.

## Architecture

**Part A — from scratch:**

```
Review text
   -> TextVectorization (15,000-word vocab, seq_len=200)
   -> Token Embedding (64-dim) + sinusoidal positional encoding
   -> Transformer Block x2 (multi-head self-attention, 2 heads + feed-forward,
      each with residual connection + layer norm)
   -> Global Average Pooling -> Dropout -> Dense(1, sigmoid)
```
1,027,009 parameters, all trained from scratch.

**Part B — fine-tuning (for your machine):**

```
Review text
   -> DistilBERT's real WordPiece tokenizer (30,522-word vocab, pretrained)
   -> DistilBERT base (66M params; embeddings + first 4 of 6 layers FROZEN)
   -> Last 2 transformer layers + classification head (TRAINABLE, ~19.5% of total)
   -> Dense(2, softmax)
```

Freezing most of the pretrained network and only fine-tuning the top —
same "adapt the head, keep pretrained knowledge mostly intact" philosophy
as Project 5's MobileNetV2 transfer learning and Project 7's mask
classifier, needed here because fine-tuning all 66M parameters is
meaningfully heavier than anything else in this portfolio and most
laptops don't have a GPU.

**Positional encoding note:** Part A uses the original Transformer
paper's fixed sinusoidal encoding (`PE(pos,2i)=sin(pos/10000^(2i/d))`) —
mathematically explicit, no extra trainable parameters. DistilBERT (Part
B) uses *learned* position embeddings instead — both are legitimate,
different design choices, not one being "more correct."

## Known Limitations

- **Part A's accuracy (87.0%) is genuinely below Project 4's simpler
  baselines** — stated as the headline finding, not buried.
- **Part B's fine-tuned model doesn't exist in this repo** — running
  `finetune_distilbert.py` yourself is required to get one, and its real
  performance is unknown until you do.
- **A cosmetic Keras warning appears** when loading Part A's saved model
  (`TransformerBlock` has no explicit `build()` method). Directly
  verified this doesn't affect correctness — save, load, and prediction
  all produce correct results despite it — but it's a legitimate
  code-cleanliness item, not silently hidden here.
- **200-token sequence length** (Part A) truncates longer reviews;
  DistilBERT (Part B) supports up to 512.

## Project Structure

```
transformer-sentiment/
├── text_preprocessing.py          # Shared text cleaning (train.py + app.py)
├── train.py                       # Part A: trains the from-scratch transformer
├── app.py                         # Part A: Streamlit app (from-scratch model only)
├── requirements.txt                # For train.py / app.py only
├── data/
│   └── imdb_reviews.csv            # Cached automatically on first train.py run
├── models/
│   ├── transformer_model.keras
│   └── vectorizer_vocab.joblib
├── metrics.json
├── README.md
├── screenshots/
└── finetune_on_your_machine/      # PART B -- run this on your own machine
    ├── finetune_distilbert.py      # Correct, mechanics-verified fine-tuning script
    └── requirements.txt             # Separate: transformers + accelerate + torch
```

## How to Run

**Part A (works right now, anywhere):**
```bash
pip install -r requirements.txt
python train.py          # ~25-35 min on CPU for the full 15-epoch run (early-stops ~epoch 9)
streamlit run app.py
```

**Part B (needs access to huggingface.co or a mirror):**
```bash
cd finetune_on_your_machine
pip install -r requirements.txt      # torch + transformers + accelerate
python finetune_distilbert.py        # downloads DistilBERT (~260MB) on first run
```
Optional flags: `--sample-size` (default 8000, full dataset is ~49K and
much slower on CPU), `--epochs`, `--unfreeze-layers`.

**Common issues:**
- `models/transformer_model.keras not found` → run `python train.py`
  first (Part A only — this has nothing to do with Part B).
- Part B's `OSError` connecting to huggingface.co → your network is
  blocking the model hub (proxy, firewall, or region). Check your
  network, or set `HF_ENDPOINT=https://hf-mirror.com`; the code itself
  doesn't need changing.

## Tech Stack

**Part A:** Python · TensorFlow/Keras (`MultiHeadAttention`) · scikit-learn · Streamlit
**Part B:** PyTorch · HuggingFace `transformers` + `accelerate`

## Key Engineering Decisions

- **An infrastructure constraint became the project's actual thesis**,
  not a footnote — the accuracy gap in Part A *is* the argument for why
  Part B's approach (pretraining) matters, demonstrated rather than
  merely claimed.
- **Verification pushed as far as it genuinely could go for Part B**,
  rather than stopping at "well, I can't download the weights, so I
  can't test any of it." Building a same-architecture, random-weight
  model from an in-code config sidesteps the network block entirely for
  everything except the specific line that needs real weights.
- **A precise, itemized account of verified vs. unverified**, not a
  blanket disclaimer — every specific claim in this README about what
  was and wasn't tested is backed by a specific command that was actually
  run.
- **Reused Project 4's exact baseline numbers** rather than
  re-measuring them, for a clean, honest apples-to-apples comparison on
  identical data and identical train/test methodology.

---

*Project 8 of my Summer 2026 AI/ML portfolio. Project 1: MNIST. Project 2: Iris. Project 3: House
Price Prediction. Project 4: IMDb Sentiment Analysis (TF-IDF vs. neural
embeddings — the baselines this project compares against). Project 5:
Dog vs Cat CNN. Project 6: Stock Price LSTM. Project 7: Real-Time Face
Mask Detector.*
