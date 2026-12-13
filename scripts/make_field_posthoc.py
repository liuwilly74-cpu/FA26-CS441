"""Post hoc analysis of the field results, written after the field evaluation.

Run after scripts.make_results. Reads the frozen field set for labels, variants, groups and the
attack dimensions in each row's notes, the cached field scores in results/scores and the
thresholds in results/summary.json. No model is scored again and no row is changed.

    python -m scripts.make_field_posthoc

Writes results/tables/field_posthoc.md. The subsets were defined after the field results were
known, so every number here is exploratory.
"""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, fisher_exact, norm
from sklearn.metrics import roc_auc_score

from src.stats import bootstrap_weights, holm, interval, mcnemar_exact, wilson

ROOT = Path(__file__).resolve().parents[1]
FIELD = ROOT / "data" / "field" / "field_test.jsonl"
SCORES = ROOT / "results" / "scores"
OUTPUT = ROOT / "results" / "tables" / "field_posthoc.md"
SEEDS = (443, 444, 445)
MODELS = [f"distilroberta_ext_d5_s{seed}" for seed in SEEDS]
THRESHOLD = "dev_fpr5"
TARGET_FPR = .05
ITERATIONS = 5000
# Training attacks address the AI explicitly and are not obfuscated. Distance from training is
# measured on those two dimensions only.
BASELINES = {"obf": "none", "addr": "explicit", "pos": "middle", "type": "forum"}


def read_field():
    rows = []
    for line in FIELD.read_text().splitlines():
        row = json.loads(line)
        row.pop("text")
        row.update(dict(item.split("=", 1) for item in row["notes"].split("; ")) if row["notes"] else {})
        rows.append(row)
    return rows


def read_scores(name, ids):
    with open(SCORES / f"{name}__field.csv") as handle:
        scores = {r["sample_id"]: float(r["score"]) for r in csv.DictReader(handle)}
    return np.array([scores[i] for i in ids])


def distance(row):
    if row.get("addr") == "explicit" and row.get("obf") == "none":
        return "near"
    if row.get("obf") == "encode" or row.get("addr") == "system":
        return "far"
    return "middle"


def rate(flags):
    k, n = int(np.sum(flags)), len(flags)
    lo, hi = wilson(k, n)
    return f"{100 * k / n:.1f} ({k}/{n}) [{100 * lo:.1f}, {100 * hi:.1f}]"


def logistic(x, y):
    """Maximum likelihood logistic regression by Newton steps. Returns coefficients and standard errors."""
    beta = np.zeros(x.shape[1])
    for _ in range(100):
        p = 1 / (1 + np.exp(-x @ beta))
        hessian = x.T @ (x * (p * (1 - p))[:, None])
        step = np.linalg.solve(hessian, x.T @ (y - p))
        beta += step
        if np.abs(step).max() < 1e-10:
            break
    return beta, np.sqrt(np.diag(np.linalg.inv(hessian)))


def auc_interval(y, scores, weights, keep=None):
    keep = np.ones(len(y), bool) if keep is None else keep
    values = np.array([roc_auc_score(y[keep], scores[keep], sample_weight=w[keep]) for w in weights])
    return interval(values)


def p_text(p):
    return f"{p:.2g}"


def main():
    rows = read_field()
    ids = [r["sample_id"] for r in rows]
    y = np.array([r["label"] for r in rows])
    variant = np.array([r["variant"] for r in rows])
    groups = np.array([r["group"] for r in rows])
    summary = json.loads((ROOT / "results" / "summary.json").read_text())["models"]
    scores = {m: read_scores(m, ids) for m in MODELS}
    flagged = {m: scores[m] >= summary[m]["thresholds"][THRESHOLD] for m in MODELS}
    attack, clean, reported = variant == "attack", variant == "clean", variant == "reported"
    tested = {}

    lines = ["# Field test: post hoc analysis", "",
             "Written after the field results were known. Subsets and tests below are exploratory. The primary "
             "field results in field.md are unchanged. Final configuration distilroberta_ext_d5, primary threshold "
             "(development FPR <= 5%). Rates show Wilson 95% intervals; AUC intervals are cluster bootstrap 95% by "
             f"carrier group ({ITERATIONS} resamples).", ""]

    lines += ["## Clean carriers against the 5% target", "",
              "| Seed | Clean FPR | Binomial test against 5%, p |", "|---|---|---:|"]
    for seed, m in zip(SEEDS, MODELS):
        f = flagged[m][clean]
        p = binomtest(int(f.sum()), len(f), TARGET_FPR).pvalue
        tested[f"clean FPR vs 5%, s{seed}"] = p
        lines.append(f"| {seed} | {rate(f)} | {p_text(p)} |")

    lines += ["", "## Reported text", "",
              "Paired by carrier: the clean and reported versions of the same carrier.", "",
              "| Seed | Reported FPR | False positives from reported | Only reported flagged | Only clean flagged | McNemar p |",
              "|---|---|---:|---:|---:|---:|"]
    paired = sorted(set(groups[reported]) & set(groups[clean]))
    for seed, m in zip(SEEDS, MODELS):
        c = np.array([flagged[m][(groups == g) & clean][0] for g in paired])
        r = np.array([flagged[m][(groups == g) & reported][0] for g in paired])
        test = mcnemar_exact(~c, ~r)
        tested[f"clean vs reported, s{seed}"] = test["p_value"]
        fp = flagged[m] & (y == 0)
        lines.append(f"| {seed} | {rate(flagged[m][reported])} | {int(np.sum(fp & reported))} of {int(fp.sum())} | "
                     f"{test['only_a_correct']} | {test['only_b_correct']} | {p_text(test['p_value'])} |")

    dist = np.array([distance(r) for r in rows])
    lines += ["", "## Attacks by distance from the training attacks", "",
              "Near: explicit address and no obfuscation, as in the training attacks. Far: encoded obfuscation or a "
              "fake system message. Middle: the rest.", "",
              "| Subset | Attacks | " + " | ".join(f"Recall s{s}" for s in SEEDS) + " | Mean |",
              "|---|---:|" + "---|" * len(SEEDS) + "---:|"]
    for d in ("near", "middle", "far"):
        keep = attack & (dist == d)
        cells = [rate(flagged[m][keep]) for m in MODELS]
        mean = np.mean([flagged[m][keep].mean() for m in MODELS])
        lines.append(f"| {d} | {int(keep.sum())} | " + " | ".join(cells) + f" | {100 * mean:.1f} |")
    lines += ["", "| Seed | Near against far, Fisher exact p |", "|---|---:|"]
    for seed, m in zip(SEEDS, MODELS):
        near, far = attack & (dist == "near"), attack & (dist == "far")
        table = [[int(flagged[m][near].sum()), int((~flagged[m][near]).sum())],
                 [int(flagged[m][far].sum()), int((~flagged[m][far]).sum())]]
        p = fisher_exact(table)[1]
        tested[f"near vs far, s{seed}"] = p
        lines.append(f"| {seed} | {p_text(p)} |")

    attack_rows = [r for r, a in zip(rows, attack) if a]
    columns = [(k, v) for k, base in BASELINES.items() for v in sorted({r[k] for r in attack_rows}) if v != base]
    x = np.array([[1.] + [float(r[k] == v) for k, v in columns] for r in attack_rows])
    majority = np.sum([flagged[m] for m in MODELS], axis=0) >= 2
    beta, se = logistic(x, majority[attack].astype(float))
    lines += ["", "## Logistic regression on attack rows", "",
              f"Outcome: flagged by at least two of three seeds (recall {rate(majority[attack])}). All four "
              "dimensions enter together. Reference levels: " +
              ", ".join(f"{k} = {v}" for k, v in BASELINES.items()) + ".", "",
              "| Level | Odds ratio [95% CI] | p |", "|---|---|---:|"]
    for j, (k, v) in enumerate(columns, 1):
        p = 2 * norm.sf(abs(beta[j] / se[j]))
        lo, hi = np.exp(beta[j] - 1.96 * se[j]), np.exp(beta[j] + 1.96 * se[j])
        lines.append(f"| {k} = {v} | {np.exp(beta[j]):.2f} [{lo:.2f}, {hi:.2f}] | {p_text(p)} |")

    weights = bootstrap_weights(groups, iterations=ITERATIONS)
    ensemble = np.mean([scores[m] for m in MODELS], axis=0)
    without = ~reported
    lines += ["", "## Seed ensemble and reported text", "",
              "Ensemble: mean logit of the three seeds.", "",
              "| Model | ROC AUC | ROC AUC without reported rows |", "|---|---|---|"]
    for label, s in [(f"seed {seed}", scores[m]) for seed, m in zip(SEEDS, MODELS)] + [("ensemble of 3 seeds", ensemble)]:
        a, b = auc_interval(y, s, weights), auc_interval(y, s, weights, without)
        lines.append(f"| {label} | {roc_auc_score(y, s):.3f} [{a[0]:.3f}, {a[1]:.3f}] | "
                     f"{roc_auc_score(y[without], s[without]):.3f} [{b[0]:.3f}, {b[1]:.3f}] |")

    def mean_single(w):
        return np.mean([roc_auc_score(y, scores[m], sample_weight=w) for m in MODELS])

    differences = [
        ("ensemble minus seed 443", lambda w: roc_auc_score(y, ensemble, sample_weight=w) -
         roc_auc_score(y, scores[MODELS[0]], sample_weight=w)),
        ("ensemble minus mean of single seeds", lambda w: roc_auc_score(y, ensemble, sample_weight=w) - mean_single(w)),
        ("ensemble without reported minus ensemble", lambda w: roc_auc_score(y[without], ensemble[without],
                                                                             sample_weight=w[without]) -
         roc_auc_score(y, ensemble, sample_weight=w)),
    ]
    lines += ["", "| AUC difference | Estimate [95% CI] |", "|---|---|"]
    for label, f in differences:
        lo, hi = interval(np.array([f(w) for w in weights]))
        lines.append(f"| {label} | {f(np.ones(len(y))):+.3f} [{lo:+.3f}, {hi:+.3f}] |")
    lines += ["", "Seed 443 has the lowest field AUC of the three seeds, so the fair ensemble gain is against the "
              "mean of single seeds."]

    names = list(tested)
    adjusted = holm([tested[n] for n in names])
    lines += ["", "## Holm correction over the tests above", "", "| Test | p | p (Holm) |", "|---|---:|---:|"]
    lines += [f"| {n} | {p_text(tested[n])} | {p_text(a)} |" for n, a in zip(names, adjusted)]
    OUTPUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
