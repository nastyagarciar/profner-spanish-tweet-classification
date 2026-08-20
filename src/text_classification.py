"""Reusable utilities for the ProfNER Spanish tweet classification project."""

from __future__ import annotations

import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import set_seed


def set_reproducibility(seed: int = 52) -> None:
    """Set the main random seeds used by the project."""
    set_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def clean_text_for_visualization(text: str) -> str:
    """Light text cleaning used only for exploratory vocabulary visualizations."""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"[^a-záéíóúñü\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_batch(examples, tokenizer, max_length: int = 128):
    """Tokenize a batch of tweets for Transformer sequence classification."""
    return tokenizer(
        examples["text"],
        padding="max_length",
        truncation=True,
        max_length=max_length,
    )


def compute_binary_metrics(eval_pred) -> dict[str, float]:
    """Compute accuracy and positive-class F1 for Hugging Face Trainer."""
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1_score": f1_score(labels, predictions),
    }


def build_prediction_file(
    tweet_ids,
    predicted_labels,
    output_path: str | Path,
) -> pd.DataFrame:
    """Build and save a two-column TSV prediction file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    predictions = pd.DataFrame({
        "id": tweet_ids,
        "label": predicted_labels,
    })
    predictions.to_csv(output_path, sep="\t", index=False)
    return predictions
