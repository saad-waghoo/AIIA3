"""Calibration of keyword confidence scores.

A score is calibrated if, among keywords given confidence ~p, a fraction ~p
are correct. We measure this on the TEST set over every returned keyword:
  ECE    expected calibration error: bin keywords by confidence (equal-width
         bins), then average |mean confidence - accuracy| weighted by bin size
  Brier  mean squared error between confidence and the 0/1 outcome

Two calibrated scores are compared:
  * Platt scaling of the CLIP hybrid's score (a 1-D logistic regression fitted
    on the train split; ranking is unchanged, only the number is rescaled)
  * the learned re-ranker's probability (logistic regression, train split)
"""
from __future__ import annotations

import numpy as np


class PlattScaler:
    def fit(self, scores, labels) -> "PlattScaler":
        from sklearn.linear_model import LogisticRegression

        self.lr = LogisticRegression(C=1e6, max_iter=1000)
        self.lr.fit(np.asarray(scores, float).reshape(-1, 1), np.asarray(labels, int))
        return self

    def __call__(self, scores) -> np.ndarray:
        s = np.asarray(scores, float).reshape(-1, 1)
        return self.lr.predict_proba(s)[:, 1] if len(s) else np.zeros(0)


def reliability(conf, correct, n_bins: int = 10) -> list[dict]:
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & ((conf < hi) | (hi == 1.0))
        if m.any():
            rows.append({"bin_low": lo, "bin_high": hi, "n": int(m.sum()),
                         "mean_conf": float(conf[m].mean()), "accuracy": float(correct[m].mean())})
    return rows


def ece(conf, correct, n_bins: int = 10) -> float:
    rows = reliability(conf, correct, n_bins)
    n = sum(r["n"] for r in rows)
    return float(sum(r["n"] / n * abs(r["mean_conf"] - r["accuracy"]) for r in rows)) if n else float("nan")


def brier(conf, correct) -> float:
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    return float(np.mean((conf - correct) ** 2)) if len(conf) else float("nan")
