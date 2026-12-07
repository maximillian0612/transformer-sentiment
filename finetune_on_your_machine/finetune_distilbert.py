"""
finetune_distilbert.py
-----------------------
PROJECT 8, Part B: Fine-tune a REAL pretrained DistilBERT

RUN THIS ON YOUR OWN MACHINE, NOT IN A RESTRICTED SANDBOX.

WHY THIS FILE IS SEPARATE FROM train.py: huggingface.co (where every
pretrained transformer's weights live) is blocked at the network level in
the sandbox this whole portfolio was built in -- confirmed directly, not
assumed:

    >>> AutoTokenizer.from_pretrained('distilbert-base-uncased')
    OSError: We couldn't connect to 'https://huggingface.co' ...

Your own machine almost certainly does not have this restriction.

WHAT WAS ACTUALLY VERIFIED vs. NOT, stated precisely:
  - The `transformers` + `accelerate` library versions, import surface,
    and the EXACT current Trainer API (see below) were verified directly
    against the installed transformers==5.15.0.
  - The full pipeline mechanics -- tokenization, Dataset, TrainingArguments,
    Trainer, an actual training step, and prediction -- were run
    end-to-end successfully using a DistilBERT with the CORRECT
    architecture but RANDOM (not pretrained) weights, and a real (if
    small) WordPiece tokenizer trained from scratch on a data sample --
    this doesn't require huggingface.co at all, since the architecture
    config is defined directly in code rather than downloaded.
  - What was NOT verified: downloading the actual pretrained weights and
    the actual DistilBERT vocabulary, since both require huggingface.co.
    This is the one difference between what ran in the sandbox and what
    will run here -- `.from_pretrained()` will succeed here where it
    failed there.

A REAL API CHANGE CAUGHT DURING VERIFICATION: many tutorials/StackOverflow
answers pass `tokenizer=tokenizer` to Trainer(). In the transformers
version tested here, that parameter has been renamed to
`processing_class` -- passing `tokenizer=` may warn or fail depending on
version. This script uses `processing_class`, confirmed correct via
`inspect.getsource(Trainer.__init__)` against the installed library.

SCOPE: freezes DistilBERT's embeddings and first 4 of 6 transformer
layers, fine-tuning only the last 2 layers + classification head -- same
"adapt the head, keep most pretrained knowledge frozen" approach as
Project 5's MobileNetV2 and Project 7's mask classifier, needed here
because fine-tuning all 66M parameters is meaningfully heavier than
anything else in this portfolio and most laptops don't have a GPU.

Install first (not in the main requirements.txt -- see README):
    pip install transformers accelerate torch

Run:
    python finetune_distilbert.py
    python finetune_distilbert.py --epochs 3 --unfreeze-layers 3
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    TrainingArguments, Trainer, DataCollatorWithPadding,
)

MODEL_NAME = "distilbert-base-uncased"
DATA_PATH = Path("data/imdb_reviews.csv")
DATA_URL = "https://raw.githubusercontent.com/SK7here/Movie-Review-Sentiment-Analysis/master/IMDB-Dataset.csv"
OUTPUT_DIR = Path("models/distilbert_finetuned")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune a real pretrained DistilBERT on IMDb sentiment.")
    parser.add_argument("--sample-size", type=int, default=8000,
                         help="Subset size (out of ~49K). Full dataset works but is slow on CPU.")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--unfreeze-layers", type=int, default=2,
                         help="Number of final transformer layers to fine-tune (of 6 total). Rest stay frozen.")
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def load_data(sample_size: int, random_state: int) -> pd.DataFrame:
    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH)
    else:
        df = pd.read_csv(DATA_URL)
        DATA_PATH.parent.mkdir(exist_ok=True)
        df.to_csv(DATA_PATH, index=False)

    df["review"] = df["review"].str.replace(r"<br\s*/?>", " ", regex=True)
    df = df.drop_duplicates(subset="review").reset_index(drop=True)
    if sample_size < len(df):
        df = df.sample(sample_size, random_state=random_state).reset_index(drop=True)
    return df


class IMDbDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)


def freeze_layers(model, unfreeze_layers: int) -> None:
    """Freezes embeddings + all but the last `unfreeze_layers` transformer
    blocks. DistilBERT has 6 transformer layers total (model.distilbert.
    transformer.layer[0..5])."""
    for param in model.distilbert.embeddings.parameters():
        param.requires_grad = False

    total_layers = len(model.distilbert.transformer.layer)
    n_freeze = max(0, total_layers - unfreeze_layers)
    for i, layer in enumerate(model.distilbert.transformer.layer):
        for param in layer.parameters():
            param.requires_grad = (i >= n_freeze)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable params: {trainable:,} / {total:,} ({trainable/total:.1%})")


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "precision": precision_score(labels, preds),
        "recall": recall_score(labels, preds),
        "f1": f1_score(labels, preds),
        "roc_auc": roc_auc_score(labels, probs[:, 1]),
    }


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.random_state)

    print("=" * 60)
    print(f"Loading data (sample size: {args.sample_size})")
    print("=" * 60)
    df = load_data(args.sample_size, args.random_state)
    labels = (df["sentiment"] == "positive").astype(int).tolist()
    texts = df["review"].tolist()

    train_texts, test_texts, train_labels, test_labels = train_test_split(
        texts, labels, test_size=0.2, random_state=args.random_state, stratify=labels
    )
    print(f"Train: {len(train_texts)}  Test: {len(test_texts)}")

    print("\nDownloading tokenizer + pretrained DistilBERT (needs internet access to huggingface.co)...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    print(f"Loaded {MODEL_NAME}: {sum(p.numel() for p in model.parameters()):,} total parameters")

    freeze_layers(model, args.unfreeze_layers)

    train_encodings = tokenizer(train_texts, truncation=True, padding=True, max_length=args.max_length)
    test_encodings = tokenizer(test_texts, truncation=True, padding=True, max_length=args.max_length)
    train_dataset = IMDbDataset(train_encodings, train_labels)
    test_dataset = IMDbDataset(test_encodings, test_labels)

    training_args = TrainingArguments(
        output_dir=str(OUTPUT_DIR / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        learning_rate=args.learning_rate,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        logging_steps=50,
        report_to=[],
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        processing_class=tokenizer,  # NOT `tokenizer=` -- see module docstring
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )

    print("\n" + "=" * 60)
    print("FINE-TUNING")
    print("=" * 60)
    trainer.train()

    print("\n" + "=" * 60)
    print("FINAL EVALUATION")
    print("=" * 60)
    metrics = trainer.evaluate()
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(OUTPUT_DIR))
    tokenizer.save_pretrained(str(OUTPUT_DIR))
    print(f"\nSaved fine-tuned model to {OUTPUT_DIR}")

    with open(OUTPUT_DIR / "metrics.json", "w") as f:
        json.dump({k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}, f, indent=2)

    print("\nCompare against Project 4 baselines and this project's from-scratch")
    print("transformer (see the main metrics.json) once this finishes.")


if __name__ == "__main__":
    main()
