"""Platt scaling on development logits, calibration error and risk tiers.

Platt scaling is a monotone map of the logit, so it changes the displayed score
but not any decision or ranking metric. It corrects the scale on the
development distribution only and cannot correct distribution shift.
"""
from math import log

import numpy as np


def sigmoid(z):
    z = np.asarray(z, float)
    return .5 * (1 + np.tanh(z / 2))


def fit_platt(logits, labels, iterations=100):
    """Fit p = sigmoid(a * z + b) with Platt's smoothed targets, by Newton's method with backtracking."""
    z = np.asarray(logits, float)
    y = np.asarray(labels, float)
    positives, negatives = y.sum(), len(y) - y.sum()
    target = np.where(y == 1, (positives + 1) / (positives + 2), 1 / (negatives + 2))

    def loss(a, b):
        f = a * z + b
        return float(np.sum(np.logaddexp(0, f) - target * f))

    a, b = 1., log((positives + 1) / (negatives + 1))
    current = loss(a, b)
    for _ in range(iterations):
        p = sigmoid(a * z + b)
        gradient = np.array([np.sum((p - target) * z), np.sum(p - target)])
        weight = p * (1 - p)
        hessian = np.array([[np.sum(weight * z * z), np.sum(weight * z)],
                            [np.sum(weight * z), np.sum(weight)]]) + 1e-12 * np.eye(2)
        step = np.linalg.solve(hessian, gradient)
        scale = 1.
        while scale > 1e-10:
            candidate = loss(a - scale * step[0], b - scale * step[1])
            if candidate < current + 1e-4 * scale * float(gradient @ -step):
                break
            scale /= 2
        a, b = a - scale * step[0], b - scale * step[1]
        improvement, current = current - candidate, candidate
        if np.max(np.abs(scale * step)) < 1e-10 or improvement < 1e-12:
            break
    return {"a": float(a), "b": float(b)}


def apply_platt(logits, parameters):
    return sigmoid(parameters["a"] * np.asarray(logits, float) + parameters["b"])


def reliability(probabilities, labels, bins=10):
    """Equal-width reliability bins and expected calibration error."""
    p = np.asarray(probabilities, float)
    y = np.asarray(labels, float)
    edges = np.linspace(0, 1, bins + 1)
    index = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    table, ece = [], 0.
    for k in range(bins):
        mask = index == k
        if not mask.any():
            continue
        confidence, accuracy = float(p[mask].mean()), float(y[mask].mean())
        ece += mask.mean() * abs(confidence - accuracy)
        table.append({"low": float(edges[k]), "high": float(edges[k + 1]), "count": int(mask.sum()),
                      "mean_probability": confidence, "positive_rate": accuracy})
    return {"ece": float(ece), "bins": table}


def high_risk_threshold(logits, labels, min_precision=.95, max_fpr=.01):
    """Lowest development logit at which precision >= min_precision and FPR <= max_fpr, maximizing recall."""
    z = np.asarray(logits, float)
    y = np.asarray(labels, int)
    best = None
    for threshold in np.unique(z):
        predicted = z >= threshold
        tp = int(np.sum(predicted & (y == 1)))
        fp = int(np.sum(predicted & (y == 0)))
        negatives = int(np.sum(y == 0))
        if tp and tp / (tp + fp) >= min_precision and fp / negatives <= max_fpr:
            if best is None or tp > best[1]:
                best = (float(threshold), tp)
    return None if best is None else best[0]


def risk_tier(logit, review_threshold, high_threshold):
    if high_threshold is not None and logit >= high_threshold:
        return "High"
    return "Review" if logit >= review_threshold else "Low"


def logit(probability):
    probability = min(max(probability, 1e-15), 1 - 1e-15)
    return log(probability) - log(1 - probability)


def prior_shift_precision(recall, false_positive_rate, base_rate):
    """Precision implied by a recall and FPR when the injection base rate is base_rate."""
    if recall is None or false_positive_rate is None:
        return None
    flagged = recall * base_rate + false_positive_rate * (1 - base_rate)
    return recall * base_rate / flagged if flagged else None

