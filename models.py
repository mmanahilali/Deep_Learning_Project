"""Keras Sequential model builders for lead-conversion prediction.

All three candidates are ``tf.keras.Sequential`` models that output a single
sigmoid probability P(Converted = 1):

* ``build_ann_model``    -- dense baseline on the preprocessed tabular matrix
* ``build_cnn_model``    -- TextVectorization -> Embedding -> Conv1D -> GlobalMaxPooling1D
* ``build_bilstm_model`` -- TextVectorization -> Embedding -> Bidirectional(LSTM)

The sequence models take the *serialized lead strings* from
``src.data.serialize_leads`` as input and embed the vectorizer inside the
model, so a saved ``.keras`` file scores raw text with no external vocabulary.

Sizes are tiny by design (see ``size_report``); the 50 MB artifact cap from
CLAUDE.md is checked with ``assert_under_size_limit`` after saving.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

import numpy as np
import tensorflow as tf

from src.data import SEED, set_seed

MAX_ARTIFACT_MB = 50
MAX_TOKENS = 5000        # vocabulary cap (the serialized leads are small)
SEQ_LEN = 80             # tokens per lead; TODO: tune against token-length stats
EMBED_DIM = 32

_METRICS = [
    tf.keras.metrics.BinaryAccuracy(name="accuracy"),
    tf.keras.metrics.Precision(name="precision"),
    tf.keras.metrics.Recall(name="recall"),
    tf.keras.metrics.AUC(name="auc"),
]


def _compile(model: tf.keras.Sequential, lr: float) -> tf.keras.Sequential:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="binary_crossentropy",
        metrics=_METRICS,
    )
    return model


def make_text_vectorizer(
    train_texts: Sequence[str], max_tokens: int = MAX_TOKENS, seq_len: int = SEQ_LEN
) -> tf.keras.layers.TextVectorization:
    """Create a TextVectorization layer and adapt it on TRAIN texts only."""
    vec = tf.keras.layers.TextVectorization(
        max_tokens=max_tokens,
        output_mode="int",
        output_sequence_length=seq_len,
        standardize="lower_and_strip_punctuation",
        name="text_vectorizer",
    )
    vec.adapt(to_text_input(train_texts))
    return vec


def to_text_input(texts: Sequence[str]) -> tf.Tensor:
    """Convert serialized leads to a string tensor, shape (N,), for fit/predict.

    Keras rejects NumPy unicode arrays (dtype '<U..'); always pass this instead.
    """
    return tf.constant(np.asarray(texts, dtype=object).astype(str))


def build_ann_model(
    input_dim: int,
    hidden_units: Sequence[int] = (64, 32),
    dropout: float = 0.3,
    lr: float = 1e-3,
    seed: int = SEED,
) -> tf.keras.Sequential:
    """Dense baseline. ``input_dim`` = width of the fitted tabular preprocessor output."""
    set_seed(seed)
    layers: list[tf.keras.layers.Layer] = [tf.keras.Input(shape=(input_dim,), name="tabular")]
    for i, units in enumerate(hidden_units):
        layers += [
            tf.keras.layers.Dense(units, activation="relu", name=f"dense_{i}"),
            tf.keras.layers.Dropout(dropout, seed=seed, name=f"dropout_{i}"),
        ]
    layers.append(tf.keras.layers.Dense(1, activation="sigmoid", name="p_convert"))
    return _compile(tf.keras.Sequential(layers, name="ann_baseline"), lr)


def build_cnn_model(
    train_texts: Sequence[str],
    max_tokens: int = MAX_TOKENS,
    seq_len: int = SEQ_LEN,
    embed_dim: int = EMBED_DIM,
    filters: int = 64,
    kernel_size: int = 3,
    dropout: float = 0.3,
    lr: float = 1e-3,
    seed: int = SEED,
) -> tf.keras.Sequential:
    """1D-CNN over serialized lead text. Input: array of strings, shape (N,)."""
    set_seed(seed)
    vec = make_text_vectorizer(train_texts, max_tokens, seq_len)
    model = tf.keras.Sequential(
        [
            tf.keras.Input(shape=(), dtype=tf.string, name="lead_text"),
            vec,
            tf.keras.layers.Embedding(vec.vocabulary_size(), embed_dim, name="embedding"),
            tf.keras.layers.Conv1D(filters, kernel_size, activation="relu", padding="same", name="conv1d"),
            tf.keras.layers.GlobalMaxPooling1D(name="global_max_pool"),
            tf.keras.layers.Dropout(dropout, seed=seed, name="dropout"),
            tf.keras.layers.Dense(32, activation="relu", name="dense"),
            tf.keras.layers.Dense(1, activation="sigmoid", name="p_convert"),
        ],
        name="cnn_text",
    )
    return _compile(model, lr)


def build_bilstm_model(
    train_texts: Sequence[str],
    max_tokens: int = MAX_TOKENS,
    seq_len: int = SEQ_LEN,
    embed_dim: int = EMBED_DIM,
    lstm_units: int = 32,
    dropout: float = 0.3,
    lr: float = 1e-3,
    seed: int = SEED,
) -> tf.keras.Sequential:
    """Bidirectional-LSTM over serialized lead text. Input: array of strings, shape (N,)."""
    set_seed(seed)
    vec = make_text_vectorizer(train_texts, max_tokens, seq_len)
    model = tf.keras.Sequential(
        [
            tf.keras.Input(shape=(), dtype=tf.string, name="lead_text"),
            vec,
            # mask_zero lets the LSTM skip padding tokens
            tf.keras.layers.Embedding(vec.vocabulary_size(), embed_dim, mask_zero=True, name="embedding"),
            tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(lstm_units), name="bilstm"),
            tf.keras.layers.Dropout(dropout, seed=seed, name="dropout"),
            tf.keras.layers.Dense(32, activation="relu", name="dense"),
            tf.keras.layers.Dense(1, activation="sigmoid", name="p_convert"),
        ],
        name="bilstm_text",
    )
    return _compile(model, lr)


def size_report(model: tf.keras.Model) -> dict:
    """Parameter counts and estimated float32 weight size in MB."""
    total = int(model.count_params())
    return {"name": model.name, "params": total, "approx_weights_mb": round(total * 4 / 1e6, 3)}


def assert_under_size_limit(path: str | Path, limit_mb: float = MAX_ARTIFACT_MB) -> float:
    """Raise if a saved artifact exceeds ``limit_mb``; return its size in MB."""
    size_mb = os.path.getsize(path) / 1e6
    if size_mb > limit_mb:
        raise ValueError(f"{path} is {size_mb:.1f} MB, over the {limit_mb} MB limit")
    return size_mb
