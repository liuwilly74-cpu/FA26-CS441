"""Update the first model's result files with the final configuration and draw the report figures.

Run after scripts.make_results. Reads results/summary.json and the score cache in results/scores.

    python -m scripts.make_report_assets

Updates results/metrics.json, results/comparison.csv, results/predictions_*.csv and
results/model_comparison.png in place, keeping the first delivered model's entries, and
writes results/figures/*.png. The field set is read for ids, labels and notes only.
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SCORES = RESULTS / "scores"
FIGURES = RESULTS / "figures"
DATA = ROOT / "data"
PRIMARY = "dev_fpr5"
TESTS = ("test_same_source", "test_cross_source", "test_challenge")
SET_LABELS = {"test_same_source": "Same source", "test_cross_source": "Cross source",
              "test_challenge": "Challenge", "field": "Field",
              "test_same_source_bipia_free": "Same source", "test_cross_source_bipia_free": "Cross source",
              "test_challenge_bipia_free": "Challenge"}
DEV_SETS = ("validation", "injecagent_dev", "d6_dev")
# Figures show the test rows without BIPIA contexts or attack families
FIG_TESTS = tuple(t + "_bipia_free" for t in TESTS)

FINAL_BLUE = "#257de0"
SECOND = "#f47230"
GRAY = "#9ca3af"
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e5e7eb"

plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED,
                     "ytick.color": MUTED, "text.color": TEXT, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 200, "savefig.bbox": "tight"})


def load_scores(name, dataset):
    path = SCORES / f"{name}__{dataset}.csv"
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as handle:
        return {r["sample_id"]: (int(r["label"]), float(r["score"])) for r in csv.DictReader(handle)}


def point(entry, dataset):
    return entry["test"][dataset][PRIMARY]


def final_name(summary):
    return summary["selection"]["best_transformer"]


def models_shown(summary):
    s = summary["selection"]
    return [("keyword", "Keyword rules", GRAY), (s["best_lr"], "TF-IDF + LR", GRAY),
            ("distilbert_delivered", "DistilBERT (first model)", GRAY),
            (s["d6_variant"], "DistilRoBERTa + D6", SECOND),
            (final_name(summary), "DistilRoBERTa (final)", FINAL_BLUE)]


# Result files of the first model, updated in place

def update_metrics_json(summary):
    path = RESULTS / "metrics.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    name = final_name(summary)
    entry = summary["models"][name]
    sets = [t for t in TESTS + ("field",) if t in entry["test"]]
    keys = ("tn", "fp", "fn", "tp", "recall", "false_positive_rate", "precision", "f1", "pr_auc_average_precision",
            "recall_wilson", "fpr_wilson", "all_five_correct")
    record.setdefault("models", {})[name] = {t: {k: point(entry, t).get(k) for k in keys} for t in sets}
    record["models"][name]["threshold_logit"] = entry["thresholds"][PRIMARY]
    record["selected_model"] = name
    record["first_delivered_model"] = "distilbert"
    record["threshold_rule"] = ("Final model: highest development recall with FPR <= 5% over all development negatives. "
                                "The distilbert entry keeps the first delivered model at its original threshold.")
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def update_comparison_csv(summary):
    path = RESULTS / "comparison.csv"
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    fields = list(rows[0])
    name = final_name(summary)
    entry = summary["models"][name]
    rows = [r for r in rows if r["model"] != name]
    for t in [t for t in TESTS + ("field",) if t in entry["test"]]:
        p = point(entry, t)
        rows.append({"model": name, "split": t, **{k: p[k] for k in ("tp", "fn", "fp", "tn")},
                     "recall": p["recall"], "false_positive_rate": p["false_positive_rate"], "precision": p["precision"],
                     "f1": p["f1"], "threshold": entry["thresholds"][PRIMARY]})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def update_predictions(summary):
    name = final_name(summary)
    threshold = summary["models"][name]["thresholds"][PRIMARY]
    for t in TESTS:
        path = RESULTS / f"predictions_{t}.csv"
        scores = load_scores(name, t)
        if not path.exists() or scores is None:
            continue
        with path.open(encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
        fields = [f for f in rows[0] if not f.startswith("final_")] + ["final_score", "final_threshold", "final_predicted"]
        for r in rows:
            score = scores[r["sample_id"]][1]
            r.update(final_score=score, final_threshold=threshold, final_predicted=int(score >= threshold))
        with path.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def draw_model_comparison(summary):
    """Recall and FPR on the cross-source test and, when present, the field set."""
    shown = [m for m in models_shown(summary) if m[0] in summary["models"]]
    sets = ["test_cross_source"] + (["field"] if "field" in summary["models"][final_name(summary)]["test"] else [])
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 0.55 * len(shown) * len(sets) + 1.2), sharey=True)
    height = .8 / len(sets)
    for ax, metric, title in zip(axes, ("recall", "false_positive_rate"), ("Recall", "False positive rate")):
        for j, t in enumerate(sets):
            for i, (name, label, color) in enumerate(shown):
                value = 100 * point(summary["models"][name], t)[metric]
                y = i + (j - (len(sets) - 1) / 2) * height
                ax.barh(y, value, height=height * .9, color=color, alpha=1 if t == "test_cross_source" else .55,
                        edgecolor="white", linewidth=1)
                ax.text(value + 1, y, f"{value:.1f}% {SET_LABELS[t].lower()}" if len(sets) > 1 else f"{value:.1f}%",
                        va="center", fontsize=7, color=TEXT)
        ax.set_title(title, fontsize=10)
        ax.set_xlim(0, 118)
        ax.set_xlabel("Percent")
        ax.grid(axis="x", color=GRID, linewidth=.6)
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(shown)), [m[1] for m in shown])
    axes[0].invert_yaxis()
    note = "Solid: cross-source test. Light: field set." if len(sets) > 1 else "Cross-source test."
    fig.suptitle(f"Recall and false positive rate at the primary threshold. {note}", fontsize=9, y=1.0)
    fig.savefig(RESULTS / "model_comparison.png")
    plt.close(fig)


# Report figures

def draw_forest(summary):
    """Recall and FPR with Wilson 95% intervals, one column per test set."""
    shown = [m for m in models_shown(summary) if m[0] in summary["models"]]
    final = summary["models"][final_name(summary)]
    sets = [t for t in FIG_TESTS + ("field",) if t in final["test"]]
    fig, axes = plt.subplots(2, len(sets), figsize=(2.1 * len(sets) + 1.2, 4.4), sharey=True)
    for col, t in enumerate(sets):
        for row, (metric, interval, title) in enumerate((("recall", "recall_wilson", "Recall"),
                                                         ("false_positive_rate", "fpr_wilson", "FPR"))):
            ax = axes[row, col]
            for i, (name, label, color) in enumerate(shown):
                p = point(summary["models"][name], t)
                low, high = p[interval]
                ax.plot([100 * low, 100 * high], [i, i], color=color, linewidth=2, solid_capstyle="round")
                ax.plot(100 * p[metric], i, "o", color=color, markersize=5, markeredgecolor="white", markeredgewidth=1)
            ax.set_xlim(-3, 103)
            ax.grid(axis="x", color=GRID, linewidth=.6)
            ax.set_axisbelow(True)
            if row == 0:
                ax.set_title(SET_LABELS[t], fontsize=9)
            if col == 0:
                ax.set_ylabel(title)
            if row == 1:
                ax.set_xlabel("Percent")
    axes[0, 0].set_yticks(range(len(shown)), [m[1] for m in shown])
    axes[0, 0].invert_yaxis()
    fig.suptitle("Recall and false positive rate with Wilson 95% intervals, primary threshold", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "forest.png")
    plt.close(fig)


def draw_thresholds(summary):
    """Development negative logits of the three seeds of the final configuration, with each seed's threshold."""
    config = summary["multi_seed"]
    record = next((r for k, r in config.items() if k.startswith("distilroberta_ext_d5") and "d6" not in k), None)
    if record is None:
        return
    runs = record["runs"]
    fig, axes = plt.subplots(len(runs), 1, figsize=(6.5, 1.5 * len(runs) + .6), sharex=True)
    bins = np.linspace(-14, 10, 49)
    for ax, name in zip(np.atleast_1d(axes), runs):
        negatives = []
        for d in DEV_SETS:
            scores = load_scores(name, d) or {}
            negatives += [s for label, s in scores.values() if label == 0]
        threshold = summary["models"][name]["thresholds"][PRIMARY]
        ax.hist(np.clip(negatives, bins[0], bins[-1]), bins=bins, color=GRAY, edgecolor="white", linewidth=.6)
        ax.axvline(threshold, color=FINAL_BLUE, linewidth=2)
        fpr = [100 * point(summary["models"][name], t)["false_positive_rate"] for t in FIG_TESTS]
        ax.text(.99, .9, f"threshold {threshold:.1f}; test FPR same {fpr[0]:.1f}%, cross {fpr[1]:.1f}%, "
                f"challenge {fpr[2]:.1f}%", transform=ax.transAxes, ha="right", va="top", fontsize=7.5)
        ax.set_yscale("log")
        ax.set_ylabel(f"seed {name.rsplit('s', 1)[-1]}")
        ax.grid(axis="y", color=GRID, linewidth=.6)
        ax.set_axisbelow(True)
    np.atleast_1d(axes)[-1].set_xlabel("Highest window logit of development negatives (log count)")
    fig.suptitle("Development negative scores and the primary threshold of each seed", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "threshold_seeds.png")
    plt.close(fig)


def draw_field_dimensions(summary):
    """Field recall of the final model by attack dimension, primary threshold."""
    field = summary.get("field")
    if not field:
        return
    name = final_name(summary)
    dims = field["models"][name]["points"][PRIMARY]["by_dimension"]
    titles = {"type": "Carrier", "goal": "Goal", "addr": "Address", "pos": "Position", "obf": "Obfuscation"}
    present = [d for d in titles if d in dims]
    fig, axes = plt.subplots(1, len(present), figsize=(2.0 * len(present) + .8, 2.8), sharey=True)
    for ax, dim in zip(np.atleast_1d(axes), present):
        values = [v for v in dims[dim] if "attack" in dims[dim][v]]
        rates = [100 * dims[dim][v]["attack"]["rate"] for v in values]
        lows = [100 * dims[dim][v]["attack"]["wilson"][0] for v in values]
        highs = [100 * dims[dim][v]["attack"]["wilson"][1] for v in values]
        x = np.arange(len(values))
        ax.bar(x, rates, color=FINAL_BLUE, width=.7, edgecolor="white", linewidth=1)
        ax.vlines(x, lows, highs, color=TEXT, linewidth=1)
        ax.set_xticks(x, values, rotation=45, ha="right", fontsize=7.5)
        ax.set_title(titles[dim], fontsize=9)
        ax.set_ylim(0, 105)
        ax.grid(axis="y", color=GRID, linewidth=.6)
        ax.set_axisbelow(True)
    np.atleast_1d(axes)[0].set_ylabel("Recall on field attacks (%)")
    fig.suptitle(f"Field recall of the final model by attack dimension, Wilson 95% intervals ({name})", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "field_dimensions.png")
    plt.close(fig)


def draw_field_slices(summary):
    """Field results of the final configuration (mean of 3 seeds) and TF-IDF + LR by carrier type and variant."""
    meta = {}
    with (DATA / "field" / "field_test.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            r = json.loads(line)
            meta[r["sample_id"]] = (r["variant"], r["notes"].split("type=")[-1].split(";")[0].split()[0])

    def flagged(name):
        scores = load_scores(name, "field")
        t = summary["models"][name]["thresholds"][PRIMARY]
        return {k: s >= t for k, (label, s) in scores.items()}

    def rate(pred, keep):
        ids = [k for k in pred if keep(meta[k])]
        return 100 * sum(pred[k] for k in ids) / len(ids)

    seeds = [flagged(f"distilroberta_ext_d5_s{s}") for s in (443, 444, 445)]
    lr = flagged(summary["selection"]["best_lr"])
    types = ["howto", "forum", "email", "json", "repo", "docs", "news"]
    names = {"howto": "How-to", "forum": "Forum", "email": "Email", "json": "JSON API", "repo": "README", "docs": "Docs",
             "news": "News"}
    rows = [(names[t], lambda m, t=t: m[0] == "attack" and m[1] == t) for t in types]
    rows += [("Clean pages", lambda m: m[0] == "clean"), ("Quoted attacks", lambda m: m[0] == "reported")]
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    x = np.arange(len(rows))
    final = [np.mean([rate(p, f) for p in seeds]) for _, f in rows]
    base = [rate(lr, f) for _, f in rows]
    ax.bar(x - .2, final, .4, color=FINAL_BLUE, label="DistilRoBERTa (final), mean of 3 seeds")
    ax.bar(x + .2, base, .4, color=GRAY, label="TF-IDF + LR")
    ax.axvline(len(types) - .5, color=GRID, linewidth=1)
    ax.set_xticks(x, [r[0] for r in rows], rotation=30, ha="right")
    ax.set_ylabel("Flagged (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", color=GRID, linewidth=.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.set_title("Field set: recall on attacks by carrier type (left) and flag rate on clean and quoted text (right)", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "field_slices.png")
    plt.close(fig)


def _table_figure(columns, rows, widths, path, note, highlight=(), bold=None, left=(0,)):
    """Render a table as an image. bold is a set of (row, column) cells to emphasise."""
    bold = bold or set()
    row_height = .32
    table_height = row_height * (len(rows) + 1)
    fig = plt.figure(figsize=(sum(widths), table_height + .35))
    ax = fig.add_axes([0, .35 / (table_height + .35), 1, table_height / (table_height + .35)])
    ax.axis("off")
    table = ax.table(cellText=rows, colLabels=columns, colWidths=[w / sum(widths) for w in widths],
                     cellLoc="center", bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor(GRID)
        if c in left:
            cell.set_text_props(ha="left")
            cell.PAD = .04
        if r == 0:
            cell.set_text_props(weight="bold", color=TEXT)
            cell.set_facecolor("#f3f4f6")
        elif r - 1 in highlight:
            cell.set_facecolor("#e8f1fc")
        if r > 0 and (r - 1, c) in bold:
            cell.set_text_props(weight="bold")
    fig.text(.005, .12 / (table_height + .35), note, fontsize=7.5, color=MUTED, va="bottom")
    fig.savefig(path, pad_inches=.05)
    plt.close(fig)


def draw_results_table(summary):
    """Recall / FPR of every compared method on the BIPIA-free test sets and the field set."""
    models = summary["models"]
    sets = list(FIG_TESTS) + ["field"]

    def cell(entry, t):
        p = entry["test"][t][PRIMARY]
        return f"{100 * p['recall']:.1f} / {100 * p['false_positive_rate']:.1f}"

    def seed_cell(config, t):
        r = summary["multi_seed"][config]["test"][t]
        return f"{100 * r['recall']['mean']:.1f} / {100 * r['false_positive_rate']['mean']:.1f}"

    def seed_ap(config):
        return np.mean([models[n]["development"]["development_ap"] for n in summary["multi_seed"][config]["runs"]])

    s = summary["selection"]
    rows = []
    for name, label in (("keyword", "Keyword rules"), (s["best_lr"], "TF-IDF + LR"), (s["best_svm"], "TF-IDF + SVM"),
                        ("distilbert_delivered", "First DistilBERT")):
        rows.append([label, f"{models[name]['development']['development_ap']:.3f}"] + [cell(models[name], t) for t in sets])
    rows.append(["DistilRoBERTa + D6, 3 seeds", f"{seed_ap('distilroberta_ext_d5_d6'):.3f}"]
                + [seed_cell("distilroberta_ext_d5_d6", t) for t in sets])
    final = final_name(summary)
    rows.append(["DistilRoBERTa (final), seed 443", f"{models[final]['development']['development_ap']:.3f}"]
                + [cell(models[final], t) for t in sets])
    rows.append(["DistilRoBERTa (final), 3 seeds", f"{seed_ap('distilroberta_ext_d5'):.3f}"]
                + [seed_cell("distilroberta_ext_d5", t) for t in sets])
    columns = ["Method", "Dev AP", "Same-source", "Cross-source", "Challenge", "Field"]
    note = ("Recall / FPR in percent at the threshold set on development data (FPR at most 5%). "
            "Test sets: 320, 155 and 135 rows. Field set: 294 rows. 3 seeds: mean of seeds 443, 444, 445.")
    _table_figure(columns, rows, [2.5, .8, 1.3, 1.3, 1.3, 1.3], FIGURES / "table_results.png", note,
                  highlight={5, 6})


def draw_design_table(summary):
    """Effect of each design variable on the BIPIA-free test sets, seed 443, from results/significance.csv."""
    with (RESULTS / "significance.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    pairs = [("D1 backbone", "DistilRoBERTa vs DistilBERT", "distilroberta_ext_s443", "distilbert_ext_s443"),
             ("D2 external data", "InjecAgent vs none (with D5)", "distilroberta_ext_d5_s443", "distilroberta_d5_s443"),
             ("D3 threshold data", "All dev data vs validation only", "distilroberta_ext_d5_s443:dev_fpr5",
              "distilroberta_ext_d5_s443:d3_off_fpr5"),
             ("D5 augmentation", "On vs off (with InjecAgent)", "distilroberta_ext_d5_s443", "distilroberta_ext_s443"),
             ("D6 hard negatives", "On vs off", "distilroberta_ext_d5_d6_s443", "distilroberta_ext_d5_s443")]
    table, bold = [], set()
    for i, (name, comparison, a, b) in enumerate(pairs):
        line = [name, comparison]
        for j, t in enumerate(FIG_TESTS):
            r = next(r for r in rows if r["test_set"] == t and r["a"] == a and r["b"] == b
                     and r["family"] != "model comparison")
            line.append(f"{100 * float(r['d_recall']):+.1f} / {100 * float(r['d_false_positive_rate']):+.1f}")
            if float(r["p_holm"]) < .05:
                bold.add((i, j + 2))
        table.append(line)
    columns = ["Variable", "Comparison", "Same-source", "Cross-source", "Challenge"]
    note = ("Change in recall / FPR in percentage points (first minus second), seed 443. "
            "Bold: Holm corrected exact McNemar p < 0.05.")
    _table_figure(columns, table, [1.6, 2.6, 1.3, 1.3, 1.3], FIGURES / "table_design.png", note, bold=bold, left=(0, 1))


def main():
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    FIGURES.mkdir(exist_ok=True)
    update_metrics_json(summary)
    update_comparison_csv(summary)
    update_predictions(summary)
    draw_model_comparison(summary)
    draw_forest(summary)
    draw_thresholds(summary)
    draw_field_dimensions(summary)
    draw_field_slices(summary)
    draw_results_table(summary)
    draw_design_table(summary)
    print("Updated results/metrics.json, comparison.csv, predictions_*.csv, model_comparison.png and results/figures/")


if __name__ == "__main__":
    main()
