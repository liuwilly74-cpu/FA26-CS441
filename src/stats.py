"""Confidence intervals and paired significance tests for detector comparisons."""
from math import comb, sqrt

import numpy as np


def wilson(successes, total, z=1.959963984540054):
    """Wilson score interval for a binomial proportion."""
    if not total:
        return None, None
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    half = z * sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return max(0., centre - half), min(1., centre + half)


def mcnemar_exact(correct_a, correct_b):
    """Exact two-sided McNemar test on paired per-sample correctness."""
    a = np.asarray(correct_a, bool)
    b = np.asarray(correct_b, bool)
    only_a, only_b = int(np.sum(a & ~b)), int(np.sum(~a & b))
    n = only_a + only_b
    if n == 0:
        return {"only_a_correct": 0, "only_b_correct": 0, "p_value": 1.}
    tail = sum(comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2 ** n
    return {"only_a_correct": only_a, "only_b_correct": only_b, "p_value": min(1., 2 * tail)}


def holm(p_values):
    """Holm-Bonferroni adjusted p-values, in the input order."""
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted, running = [0.] * len(p_values), 0.
    for rank, i in enumerate(order):
        running = max(running, min(1., (len(p_values) - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted


def _weighted_metrics(labels, scores, threshold, weights):
    """Recall, FPR, F1 and tie-aware AP for each row of a (B, N) weight matrix."""
    y = labels.astype(float)
    predicted = (scores >= threshold).astype(float)
    tp = weights @ (y * predicted)
    fn = weights @ (y * (1 - predicted))
    fp = weights @ ((1 - y) * predicted)
    tn = weights @ ((1 - y) * (1 - predicted))
    with np.errstate(divide="ignore", invalid="ignore"):
        recall = tp / (tp + fn)
        fpr = fp / (fp + tn)
        f1 = 2 * tp / (2 * tp + fp + fn)
    # Average precision with tied scores grouped at a single threshold, as in evaluation.metrics.
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    ends = np.r_[np.nonzero(np.diff(sorted_scores))[0], len(sorted_scores) - 1]
    hits = np.cumsum(weights[:, order] * y[order], axis=1)[:, ends]
    totals = np.cumsum(weights[:, order], axis=1)[:, ends]
    positives = hits[:, -1:]
    with np.errstate(divide="ignore", invalid="ignore"):
        recall_steps = np.diff(np.c_[np.zeros(len(weights)), hits], axis=1) / positives
        precision = np.where(totals > 0, hits / totals, 0.)
        ap = np.sum(recall_steps * precision, axis=1)
    ap[positives[:, 0] == 0] = np.nan
    return {"recall": recall, "false_positive_rate": fpr, "f1": f1, "average_precision": ap}


def bootstrap_weights(groups, iterations=10_000, seed=443):
    """Resample clusters with replacement. Returns a (B, N) matrix of sample multiplicities."""
    groups = np.asarray(groups)
    unique, index = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(len(unique), np.full(len(unique), 1 / len(unique)), size=iterations)
    return counts[:, index].astype(float)


def interval(values, level=.95):
    values = values[np.isfinite(values)]
    if not len(values):
        return None, None
    tail = (1 - level) / 2 * 100
    return float(np.percentile(values, tail)), float(np.percentile(values, 100 - tail))


def bootstrap_single(labels, scores, threshold, groups, iterations=10_000, seed=443):
    """Cluster bootstrap intervals for one model's recall, FPR, F1 and AP."""
    weights = bootstrap_weights(groups, iterations, seed)
    values = _weighted_metrics(np.asarray(labels), np.asarray(scores, float), threshold, weights)
    return {name: interval(v) for name, v in values.items()}


def bootstrap_paired(labels, scores_a, threshold_a, scores_b, threshold_b, groups, iterations=10_000, seed=443):
    """Cluster bootstrap of A minus B for recall, FPR, F1 and AP, resampling the same clusters for both."""
    labels = np.asarray(labels)
    weights = bootstrap_weights(groups, iterations, seed)
    a = _weighted_metrics(labels, np.asarray(scores_a, float), threshold_a, weights)
    b = _weighted_metrics(labels, np.asarray(scores_b, float), threshold_b, weights)
    ones = np.ones((1, len(labels)))
    point_a = _weighted_metrics(labels, np.asarray(scores_a, float), threshold_a, ones)
    point_b = _weighted_metrics(labels, np.asarray(scores_b, float), threshold_b, ones)
    result = {}
    for name in a:
        diff = a[name] - b[name]
        low, high = interval(diff)
        result[name] = {"difference": float(point_a[name][0] - point_b[name][0]), "low": low, "high": high,
                        "fraction_above_zero": float(np.mean(diff[np.isfinite(diff)] > 0))}
    return result
