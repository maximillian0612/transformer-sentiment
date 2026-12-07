"""
train.py
--------
PROJECT 8, Part A: Transformer Encoder Trained From Scratch

TRAINING / EVALUATION SCRIPT ONLY. No Streamlit code lives here.

Builds a small Transformer encoder (multi-head self-attention +
feed-forward blocks, Keras's built-in MultiHeadAttention layer) from
scratch on the same IMDb dataset used in Project 4, for a direct,
comparable result against that project's two baselines:

    TF-IDF + Logistic Regression:  90.4% accuracy (Project 4)
    Embedding + GlobalAvgPool NN:  88.5% accuracy (Project 4)

IMPORTANT CONTEXT (see README for the full story): this project was
originally scoped as fine-tuning a pretrained DistilBERT. That isn't
possible in this sandbox -- huggingface.co is blocked at the network
level here (confirmed directly: the `transformers` library installs
fine from PyPI, but any call to `.from_pretrained()` fails with a clean
connectivity error). This script is the fully-real, fully-tested
alternative: the same self-attention architecture, trained from scratch
instead of fine-tuned. See finetune_on_your_machine/ for correct,
ready-to-run fine-tuning code for a machine that CAN reach
huggingface.co (almost certainly including yours).

A real debugging note worth keeping: the first version of this script
used Keras's default Adam learning rate (1e-3) and the model's accuracy
stayed flat at ~50% (chance level) for 2 full epochs -- transformers are
well known to be sensitive to learning rate, especially without
pretraining's stabilizing effect. Dropping to 1e-4 fixed it immediately;
by epoch 9 on a small subset, validation accuracy went from stuck-at-50%
to 82%.

Outputs:
    models/transformer_model.keras
    metrics.json
    screenshots/*.png

Run:
    python train.py
    python train.py --epochs 15 --embed-dim 128
"""

import argparse
import json
import locale
import sys
from datetime import datetime
from pathlib import Path

if sys.platform == "win32":
    locale.getpreferredencoding = lambda do_setlocale=True: "utf-8"
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, ConfusionMatrixDisplay,
)
import joblib

from text_preprocessing import clean_text

DATA_PATH = Path("data/imdb_reviews.csv")
DATA_URL = "https://raw.githubusercontent.com/SK7here/Movie-Review-Sentiment-Analysis/master/IMDB-Dataset.csv"
MODELS_DIR = Path("models")
SCREENSHOTS_DIR = Path("screenshots")
METRICS_PATH = Path("metrics.json")
MODEL_PATH = MODELS_DIR / "transformer_model.keras"
VECTORIZER_VOCAB_PATH = MODELS_DIR / "vectorizer_vocab.joblib"

# Project 4's already-measured, documented baselines -- not recomputed
# here, just carried forward for an honest side-by-side comparison.
PROJECT_4_BASELINES = {
    "tfidf_logreg": {"accuracy": 0.9044, "roc_auc": 0.9655},
    "embedding_nn": {"accuracy": 0.8850, "roc_auc": 0.9560},
}


class TransformerBlock(tf.keras.layers.Layer):
    """One encoder block: multi-head self-attention + feed-forward, each
    with a residual connection and layer norm -- the standard Transformer
    encoder block from "Attention Is All You Need," built on Keras's
    built-in (correct, tested) MultiHeadAttention rather than hand-rolled
    matrix ops."""

    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.dropout_rate = dropout
        self.att = tf.keras.layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim // num_heads)
        self.ffn = tf.keras.Sequential([
            tf.keras.layers.Dense(ff_dim, activation="relu"),
            tf.keras.layers.Dense(embed_dim),
        ])
        self.layernorm1 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.dropout1 = tf.keras.layers.Dropout(dropout)
        self.dropout2 = tf.keras.layers.Dropout(dropout)

    def call(self, inputs, training=False, return_attention_scores=False):
        if return_attention_scores:
            attn_output, attn_scores = self.att(inputs, inputs, return_attention_scores=True)
        else:
            attn_output = self.att(inputs, inputs)
            attn_scores = None
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(inputs + attn_output)
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        out2 = self.layernorm2(out1 + ffn_output)
        if return_attention_scores:
            return out2, attn_scores
        return out2

    def get_config(self):
        config = super().get_config()
        config.update({"embed_dim": self.embed_dim, "num_heads": self.num_heads,
                        "ff_dim": self.ff_dim, "dropout": self.dropout_rate})
        return config


def sinusoidal_positional_encoding(seq_len: int, embed_dim: int) -> tf.Tensor:
    """
    The original Transformer paper's fixed (non-learned) positional
    encoding:  PE(pos, 2i) = sin(pos / 10000^(2i/d)), PE(pos, 2i+1) = cos(...).
    Contrast with BERT/DistilBERT (see finetune_on_your_machine/), which
    use LEARNED position embeddings instead -- both are legitimate
    design choices; this project uses the original's more mathematically
    explicit version deliberately, since it needs no extra trainable
    parameters and directly shows the "different frequency per dimension"
    idea rather than hiding it inside a trained lookup table.
    """
    positions = np.arange(seq_len)[:, np.newaxis]
    dims = np.arange(embed_dim)[np.newaxis, :]
    angle_rates = 1 / np.power(10000, (2 * (dims // 2)) / np.float32(embed_dim))
    angles = positions * angle_rates
    angles[:, 0::2] = np.sin(angles[:, 0::2])
    angles[:, 1::2] = np.cos(angles[:, 1::2])
    return tf.cast(angles, dtype=tf.float32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a from-scratch Transformer sentiment classifier.")
    parser.add_argument("--vocab-size", type=int, default=15000)
    parser.add_argument("--seq-len", type=int, default=200)
    parser.add_argument("--embed-dim", type=int, default=64)
    parser.add_argument("--num-heads", type=int, default=2)
    parser.add_argument("--ff-dim", type=int, default=128)
    parser.add_argument("--num-blocks", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--learning-rate", type=float, default=1e-4,
                         help="NOT Keras's Adam default (1e-3) -- see module docstring for why.")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def load_and_clean_data() -> pd.DataFrame:
    if DATA_PATH.exists():
        print(f"Loading cached data from {DATA_PATH}")
        df = pd.read_csv(DATA_PATH)
    else:
        print(f"Downloading data from {DATA_URL}")
        df = pd.read_csv(DATA_URL)
        DATA_PATH.parent.mkdir(exist_ok=True)
        df.to_csv(DATA_PATH, index=False)

    print("=" * 60)
    print("DATA INSPECTION")
    print("=" * 60)
    print(f"Shape: {df.shape}")
    n_dupes = int(df["review"].duplicated().sum())
    df = df.drop_duplicates(subset="review").reset_index(drop=True)
    print(f"Dropped {n_dupes} duplicate reviews")
    df["review"] = df["review"].apply(clean_text)
    print(f"Final shape: {df.shape}")
    return df


def build_model(vectorizer, args) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(1,), dtype=tf.string)
    x = vectorizer(inputs)
    token_embed = tf.keras.layers.Embedding(args.vocab_size, args.embed_dim, mask_zero=True)(x)
    x = token_embed + sinusoidal_positional_encoding(args.seq_len, args.embed_dim)
    for i in range(args.num_blocks):
        x = TransformerBlock(args.embed_dim, args.num_heads, args.ff_dim, name=f"transformer_block_{i}")(x)
    x = tf.keras.layers.GlobalAveragePooling1D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    model = tf.keras.Model(inputs, outputs, name="transformer_sentiment")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.learning_rate),
        loss="binary_crossentropy", metrics=["accuracy"],
    )
    return model


def evaluate_binary(y_true, y_pred, y_proba) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
    }


def plot_training_history(history) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(history.history["loss"], label="train")
    axes[0].plot(history.history["val_loss"], label="val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[1].plot(history.history["accuracy"], label="train")
    axes[1].plot(history.history["val_accuracy"], label="val")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    plt.tight_layout()
    path = SCREENSHOTS_DIR / "training_history.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")


def plot_roc_and_confusion(y_true, y_pred, y_proba) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(fpr, tpr, label=f"Transformer (AUC={auc:.3f})")
    tfidf_auc = PROJECT_4_BASELINES["tfidf_logreg"]["roc_auc"]
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4, label="Random guessing")
    axes[0].axhline(0, color="none")  # keep layout consistent
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title(f"ROC Curve (Project 4's TF-IDF baseline: AUC={tfidf_auc:.3f})")
    axes[0].legend()

    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["negative", "positive"])
    disp.plot(ax=axes[1], cmap="Blues", colorbar=False)
    axes[1].set_title("Confusion Matrix")
    plt.tight_layout()
    path = SCREENSHOTS_DIR / "roc_and_confusion.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")


def plot_baseline_comparison(transformer_metrics: dict) -> None:
    names = ["TF-IDF + LogReg\n(Project 4)", "Embedding NN\n(Project 4)", "Transformer\n(from scratch)"]
    accs = [PROJECT_4_BASELINES["tfidf_logreg"]["accuracy"] * 100,
            PROJECT_4_BASELINES["embedding_nn"]["accuracy"] * 100,
            transformer_metrics["accuracy"] * 100]
    colors = ["steelblue", "steelblue", "seagreen"]
    plt.figure(figsize=(8, 5))
    bars = plt.bar(names, accs, color=colors)
    plt.ylabel("Test Accuracy (%)")
    plt.title("Project 4 Baselines vs. This Project's From-Scratch Transformer")
    plt.ylim(0, 100)
    for bar, acc in zip(bars, accs):
        plt.text(bar.get_x() + bar.get_width() / 2, acc + 1, f"{acc:.1f}%", ha="center")
    plt.tight_layout()
    path = SCREENSHOTS_DIR / "baseline_comparison.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")


def plot_attention_example(model, vectorizer, review_text: str, args) -> None:
    """
    Visualizes what the FIRST transformer block's attention actually
    looks at for one real review -- the attention-based equivalent of
    Project 4's word-coefficient plot and Project 5/7's Grad-CAM. Sums
    attention received across heads and query positions as a simple
    per-token importance proxy.
    """
    tokens = vectorizer([review_text]).numpy()[0]
    vocab = vectorizer.get_vocabulary()
    words = [vocab[t] if t < len(vocab) else "" for t in tokens]

    embed_layer = model.get_layer(index=2)  # Embedding layer
    token_embed = embed_layer(tokens[np.newaxis, :])
    x = token_embed + sinusoidal_positional_encoding(args.seq_len, args.embed_dim)

    first_block = None
    for layer in model.layers:
        if isinstance(layer, TransformerBlock):
            first_block = layer
            break
    _, attn_scores = first_block(x, training=False, return_attention_scores=True)
    # attn_scores shape: (1, num_heads, seq_len, seq_len) -- average heads,
    # sum how much attention each token RECEIVES across all query positions
    attn_received = tf.reduce_mean(attn_scores[0], axis=0)  # (seq_len, seq_len)
    importance = tf.reduce_sum(attn_received, axis=0).numpy()  # (seq_len,)

    n_show = min(30, int(np.sum(tokens > 0)))
    fig, ax = plt.subplots(figsize=(12, 3.5))
    ax.bar(range(n_show), importance[:n_show], color="steelblue")
    ax.set_xticks(range(n_show))
    ax.set_xticklabels(words[:n_show], rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("Attention received\n(summed over heads + queries)")
    ax.set_title("What the First Transformer Block Attends To (one real review)")
    plt.tight_layout()
    path = SCREENSHOTS_DIR / "attention_example.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")


def main() -> None:
    args = parse_args()
    tf.keras.utils.set_random_seed(args.random_state)
    MODELS_DIR.mkdir(exist_ok=True)
    SCREENSHOTS_DIR.mkdir(exist_ok=True)

    df = load_and_clean_data()
    X = df["review"].to_numpy(dtype=object)  # pandas 3.x Arrow-string fix, same as Project 4
    y = (df["sentiment"] == "positive").astype(int).to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state, stratify=y
    )
    print(f"\nTrain: {len(X_train)}  Test: {len(X_test)}")

    vectorizer = tf.keras.layers.TextVectorization(max_tokens=args.vocab_size, output_sequence_length=args.seq_len)
    vectorizer.adapt(X_train)
    print(f"Vocabulary size: {vectorizer.vocabulary_size()}")

    model = build_model(vectorizer, args)
    model.summary()
    print(f"\nTotal parameters: {model.count_params():,}")

    early_stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)
    X_train_arr = np.array(X_train, dtype=object)
    X_test_arr = np.array(X_test, dtype=object)

    history = model.fit(
        X_train_arr, y_train, validation_split=0.1, epochs=args.epochs,
        batch_size=32, callbacks=[early_stop], verbose=2,
    )
    plot_training_history(history)

    y_proba = model.predict(X_test_arr, verbose=0).flatten()
    y_pred = (y_proba >= 0.5).astype(int)
    test_metrics = evaluate_binary(y_test, y_pred, y_proba)
    print("\n" + "=" * 60)
    print("TEST SET RESULTS -- Transformer (from scratch)")
    print("=" * 60)
    for k, v in test_metrics.items():
        print(f"  {k}: {v:.4f}")

    print("\n" + "=" * 60)
    print("COMPARISON WITH PROJECT 4 BASELINES")
    print("=" * 60)
    print(f"{'Model':30s} {'Accuracy':>10s} {'ROC-AUC':>10s}")
    print(f"{'TF-IDF + LogReg':30s} {PROJECT_4_BASELINES['tfidf_logreg']['accuracy']:>10.4f} {PROJECT_4_BASELINES['tfidf_logreg']['roc_auc']:>10.4f}")
    print(f"{'Embedding NN':30s} {PROJECT_4_BASELINES['embedding_nn']['accuracy']:>10.4f} {PROJECT_4_BASELINES['embedding_nn']['roc_auc']:>10.4f}")
    print(f"{'Transformer (from scratch)':30s} {test_metrics['accuracy']:>10.4f} {test_metrics['roc_auc']:>10.4f}")

    plot_roc_and_confusion(y_test, y_pred, y_proba)
    plot_baseline_comparison(test_metrics)
    plot_attention_example(model, vectorizer, X_test_arr[0], args)

    model.save(MODEL_PATH)
    joblib.dump(vectorizer.get_vocabulary(), VECTORIZER_VOCAB_PATH)
    print(f"\nSaved {MODEL_PATH}")
    print(f"Saved {VECTORIZER_VOCAB_PATH}")

    metrics_out = {
        "transformer_from_scratch": test_metrics,
        "project_4_baselines": PROJECT_4_BASELINES,
        "architecture": {
            "vocab_size": args.vocab_size, "seq_len": args.seq_len, "embed_dim": args.embed_dim,
            "num_heads": args.num_heads, "ff_dim": args.ff_dim, "num_blocks": args.num_blocks,
            "total_params": int(model.count_params()),
        },
        "learning_rate_used": args.learning_rate,
        "epochs_trained": len(history.history["loss"]),
        "n_train": len(X_train), "n_test": len(X_test),
        "random_state": args.random_state,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics_out, f, indent=2)
    print(f"Saved {METRICS_PATH}")
    print("\nDone. Run 'streamlit run app.py' next.")


if __name__ == "__main__":
    main()
