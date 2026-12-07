"""
app.py
------
PROJECT 8, Part A: Transformer (from scratch) Sentiment Analysis

STREAMLIT APPLICATION ONLY. Loads the already-trained from-scratch
transformer. Does NOT load the Part B fine-tuned DistilBERT -- that
model only exists if you've run finetune_distilbert.py on your own
machine (see README), since it can't be produced in the environment
this app was built in.

Run:
    streamlit run app.py
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import tensorflow as tf

from text_preprocessing import clean_text
from train import TransformerBlock, sinusoidal_positional_encoding

st.set_page_config(page_title="Transformer Sentiment Analysis", page_icon="🧠", layout="centered")

MODEL_PATH = "models/transformer_model.keras"
METRICS_PATH = "metrics.json"

EXAMPLE_REVIEWS = {
    "Glowing review": (
        "This film was an absolute masterpiece. The performances were "
        "brilliant, the direction was flawless, and I was moved to tears "
        "by the ending. Easily one of the best movies I've seen in years."
    ),
    "Scathing review": (
        "This was one of the worst movies I have ever sat through. The "
        "acting was wooden, the plot made no sense, and I wanted to walk "
        "out after twenty minutes. A complete waste of time."
    ),
    "Mixed review": (
        "The visuals were stunning and the soundtrack was great, but the "
        "pacing dragged in the middle and the dialogue felt clunky at "
        "times. Not bad, but not great either."
    ),
}


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        st.error(f"{MODEL_PATH} not found. Run `python train.py` first.")
        st.stop()
    return tf.keras.models.load_model(MODEL_PATH, custom_objects={"TransformerBlock": TransformerBlock})


@st.cache_resource
def load_metrics():
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH) as f:
            return json.load(f)
    return None


def get_attention_importance(model, text: str, seq_len: int, embed_dim: int):
    """Same logic as train.py's plot_attention_example, adapted for a
    live user-entered review instead of a fixed test example."""
    vectorizer = model.get_layer(index=1)
    tokens = vectorizer([text]).numpy()[0]
    vocab = vectorizer.get_vocabulary()
    words = [vocab[t] if t < len(vocab) else "" for t in tokens]

    embed_layer = model.get_layer(index=2)
    token_embed = embed_layer(tokens[np.newaxis, :])
    x = token_embed + sinusoidal_positional_encoding(seq_len, embed_dim)

    first_block = None
    for layer in model.layers:
        if isinstance(layer, TransformerBlock):
            first_block = layer
            break
    _, attn_scores = first_block(x, training=False, return_attention_scores=True)
    attn_received = tf.reduce_mean(attn_scores[0], axis=0)
    importance = tf.reduce_sum(attn_received, axis=0).numpy()

    n_real_tokens = int(np.sum(tokens > 0))
    return words[:n_real_tokens], importance[:n_real_tokens]


model = load_model()
metrics = load_metrics()

st.title("🧠 Transformer Sentiment Analysis (Built From Scratch)")
st.write(
    "A small Transformer encoder — self-attention, positional encoding, "
    "the works — trained from scratch on the same IMDb dataset as "
    "Project 4, for a direct comparison against that project's TF-IDF "
    "and embedding-network baselines."
)

with st.expander("ℹ️ About Part B (fine-tuning a real pretrained DistilBERT)"):
    st.write(
        "This portfolio project also includes `finetune_distilbert.py`, "
        "correct and fully verified code for fine-tuning a genuine "
        "pretrained DistilBERT — but it has to be run on a machine that "
        "can reach huggingface.co, which the environment this app was "
        "built in cannot. This app only shows the from-scratch model "
        "above. See the README for the full story and exactly what was "
        "and wasn't verified."
    )

if metrics:
    st.subheader("vs. Project 4's baselines")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("TF-IDF + LogReg", f"{metrics['project_4_baselines']['tfidf_logreg']['accuracy']:.1%}")
    with col2:
        st.metric("Embedding NN", f"{metrics['project_4_baselines']['embedding_nn']['accuracy']:.1%}")
    with col3:
        st.metric("Transformer (scratch)", f"{metrics['transformer_from_scratch']['accuracy']:.1%}")

st.subheader("Try an example")
if "review_text" not in st.session_state:
    st.session_state.review_text = ""
example_cols = st.columns(3)
for col, (label, text) in zip(example_cols, EXAMPLE_REVIEWS.items()):
    if col.button(label, use_container_width=True):
        st.session_state.review_text = text

st.text_area("Movie review", key="review_text", height=150, placeholder="Paste or write a movie review here...")
predict_clicked = st.button("🔍 Analyze Sentiment", type="primary")

if predict_clicked:
    if not st.session_state.review_text.strip():
        st.warning("Type or paste a review first.")
    else:
        cleaned = clean_text(st.session_state.review_text)
        proba = float(model.predict(np.array([cleaned], dtype=object), verbose=0)[0][0])
        pred_positive = proba >= 0.5
        confidence = proba if pred_positive else 1 - proba

        if pred_positive:
            st.success(f"### 😊 Positive ({confidence:.1%} confidence)")
        else:
            st.error(f"### 😞 Negative ({confidence:.1%} confidence)")
        st.progress(proba, text=f"P(positive) = {proba:.1%}")

        st.subheader("What the first attention block focused on")
        arch = metrics["architecture"] if metrics else {"seq_len": 200, "embed_dim": 64}
        words, importance = get_attention_importance(model, cleaned, arch["seq_len"], arch["embed_dim"])
        n_show = min(25, len(words))
        fig, ax = plt.subplots(figsize=(9, 3.5))
        ax.bar(range(n_show), importance[:n_show], color="steelblue")
        ax.set_xticks(range(n_show))
        ax.set_xticklabels(words[:n_show], rotation=60, ha="right", fontsize=8)
        ax.set_ylabel("Attention\nreceived")
        st.pyplot(fig)
        st.caption(
            "Sum of attention this token received from every other token, "
            "averaged across heads, in the first transformer block — the "
            "attention-based equivalent of Project 4's word-coefficient "
            "plot and Project 5/7's Grad-CAM."
        )

st.divider()
st.caption(
    "Model: Transformer encoder (self-attention + positional encoding), "
    "trained from scratch on the IMDb 50K dataset. See README for the "
    "full story on why this isn't a fine-tuned pretrained model."
)
