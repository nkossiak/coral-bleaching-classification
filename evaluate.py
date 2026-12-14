#   Score Test Predictions & Estimate Uncertainty
#   Reads predictions/<model>_seed<n>.csv (see README.md) and writes to results/:
#   summary.md, metrics_by_seed.csv, metrics.png and confusion.png.
#
#   python evaluate.py                                                          # normal run: 3 seeds per model
#   python evaluate.py --seeds 1                                                # quick check after a single training run
#   python evaluate.py --cluster photo                                          # bootstrap resamples photos instead of sites
#   python evaluate.py --pred-dir other_predictions --results-dir other_results # read from / save to different folders
#   python evaluate.py --help                                                   # list all options

import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import MODELS, PRED_DIR, RESULTS_DIR, SPLIT_DIR

METRICS = ("Accuracy", "Macro F1")
COMPARISONS = (("cnn_aug", "cnn"), ("cnn_aug", "resnet18"))
COLORS = {"cnn": "#257de0", "cnn_aug": "#f47230", "resnet18": "#00b894"}
# A Probability at This or Above will be Labled as Bleached
BLEACHED_THRESHOLD = 0.5
# Four Possible Outcomes: 
# (Bleached is the "Positive" Class, It Made Sense at the Time)
#   TN: Healthy, Predicted Healthy     
#   FP: Healthy, Predicted Bleached (False Alarm)
#   FN: Bleached, Predicted Healthy (Missed)     
#   TP: Bleached, Predicted Bleached
OUTCOMES = ("TN", "FP", "FN", "TP")

# Load & Validate All Prediction Files
# Returns (test table, {model: {seed: array of P(bleached), in test.csv order}})
def load_predictions(pred_dir=PRED_DIR, split_dir=SPLIT_DIR, seeds_expected=3):
    # Bring in Test Images Truth
    test = pd.read_csv(Path(split_dir) / "test.csv")
    # Setup Containers for the 3 Models
    probabilities = {model: {} for model in MODELS}


    for file in sorted(Path(pred_dir).glob("*.csv")):
        # Ensure File is MODEL_seedNUM.csv
        name_match = re.fullmatch(r"(.+)_seed(\d+)", file.stem)

        # If not It's a Rando FIle
        if not name_match or name_match[1] not in MODELS:
            raise ValueError(f"Unexpected file name {file.name}; use <model>_seed<n>.csv "
                             f"with a model from {list(MODELS)}")
        
        model = name_match[1]
        seed = int(name_match[2])
        predictions = pd.read_csv(file)

        # Find the Three Columns We Need: path, label, prob_bleached
        if not {"path", "label", "prob_bleached"} <= set(predictions.columns):
            raise ValueError(f"{file.name} needs columns path, label, prob_bleached")

        # Check For Any Duplicates or Missing Images
        if predictions["path"].duplicated().any() or set(predictions["path"]) != set(test["path"]):
            raise ValueError(f"{file.name} does not contain exactly the images in test.csv")

        # Put the Rows in the Same Order as test.csv
        predictions = predictions.set_index("path").loc[test["path"]]

        # Verify Labels Are Exaclty Equal to test.csv (The Gold Standard)
        if (predictions["label"].to_numpy() != test["label"].to_numpy()).any():
            raise ValueError(f"{file.name} has labels that disagree with test.csv "
                             "(0 = healthy, 1 = bleached)")

        # Error out If prob_bleached is Outside 0 - 1
        prob_bleached = predictions["prob_bleached"].to_numpy(float)
        if not ((prob_bleached >= 0) & (prob_bleached <= 1)).all():
            raise ValueError(f"{file.name}: prob_bleached must be between 0 and 1 "
                             "(apply softmax first)")

        probabilities[model][seed] = prob_bleached

    # Verify that We Have The Correct Seeds Amount
    for model, seed_runs in probabilities.items():
        if len(seed_runs) != seeds_expected:
            raise ValueError(f"{model} has {len(seed_runs)} prediction files, "
                             f"expected {seeds_expected}")

    return test, probabilities


# Turn Each Image into a Row Marking Its Outcome: [TN, FP, FN, TP] (EX. (FN) Becomes [0, 0, 1, 0])
def outcome_counts(true_labels, predicted_labels):
    # Number Outcome: TN=0, FP=1, FN=2, TP=3
    outcome_number = 2 * np.asarray(true_labels) + np.asarray(predicted_labels)
    # Return Array with 1 in Correct Index
    return np.eye(4)[outcome_number]

# Returns Accuracy & Macro F1 from Outcome Counts
def metrics_from_counts(counts):
    counts = np.asarray(counts, dtype=float)
    # "..." Means "Every Row", So This Also Works When There are Many Sets of Counts
    true_neg = counts[..., 0]
    false_pos = counts[..., 1]
    false_neg = counts[..., 2]
    true_pos = counts[..., 3]

    # Accuracy: Share of All Images Predicted Correctly (Based on Classic Formula)
    accuracy = (true_neg + true_pos) / (true_neg + false_pos + false_neg + true_pos)

    # HELPER FUNCTION: F1 for One Class: 2 x Correct / (2 x Correct + All Mistakes)
    def f1_score(correct):
        denominator = 2 * correct + false_pos + false_neg
        return np.divide(2 * correct, denominator, out=np.zeros_like(denominator),
                         where=denominator > 0)

    # Macro F1: the Plain Average of the Healthy F1 & the Bleached F1
    macro_f1 = (f1_score(true_neg) + f1_score(true_pos)) / 2

    return np.stack([accuracy, macro_f1], axis=-1)


# Re-Score Every Model on 10,000 Resampled Test Sets: {model: array [draw, (Accuracy, Macro F1)]}
def bootstrap(true_labels, groups, probabilities, n_boot=10_000, bootstrap_seed=0):
    # Give Each Site a Number
    site_index, site_names = pd.factorize(groups)
    site_count = len(site_names)

    # Each Draw Picks site_count Sites at Random, with Replacement (Some Twice, Some Not at All)
    # site_draws[draw, site] = How Many Times That Site was Picked in That Draw
    random_generator = np.random.default_rng(bootstrap_seed)
    site_draws = random_generator.multinomial(site_count, np.full(site_count, 1 / site_count), size=n_boot)

    resampled_scores = {}
    for model, seed_runs in probabilities.items():
        scores_per_seed = []
        for prob_bleached in seed_runs.values():
            predicted_labels = prob_bleached >= BLEACHED_THRESHOLD

            # Add Up the [TN, FP, FN, TP] Counts for Each Site
            counts_per_site = np.zeros((site_count, 4))
            np.add.at(counts_per_site, site_index, outcome_counts(true_labels, predicted_labels))

            # Counts for Each Draw = Each Site's Counts x How Many Times It was Picked
            counts_per_draw = site_draws @ counts_per_site
            scores_per_seed.append(metrics_from_counts(counts_per_draw))

        # Average Over the Training Seeds, Draw by Draw
        resampled_scores[model] = np.mean(scores_per_seed, axis=0)

    return resampled_scores

# One Row per Model & Seed: Accuracy, Macro F1 & the Four Outcome Counts
def by_seed_table(true_labels, probabilities):
    rows = []
    
    # Go Through Every Training Run: 3 Models x 3 Seeds = 9 Rows
    for model, seed_runs in probabilities.items():
    
        for seed, prob_bleached in seed_runs.items():
            # Turn Probabilities into Predictions
            counts = outcome_counts(true_labels, prob_bleached >= BLEACHED_THRESHOLD).sum(axis=0)
            
            # Score This Run from Its Counts
            accuracy, macro_f1 = metrics_from_counts(counts)
            row = {"model": model, "seed": seed, "Accuracy": accuracy, "Macro F1": macro_f1}
            
            # Add the Four Counts as Columns: TN, FP, FN, TP (Used for the Confusion Plot)
            for outcome, count in zip(OUTCOMES, counts):
                row[outcome] = int(count)
            rows.append(row)
    
    return pd.DataFrame(rows)


# Build summary.md: the Results Table & the Uncertainty Table
# Returns (per-seed table, summary text)
def summarise(test, probabilities, n_boot=10_000, cluster="site"):
    true_labels = test["label"].to_numpy()
    table = by_seed_table(true_labels, probabilities)
    resampled_scores = bootstrap(true_labels, test[cluster], probabilities, n_boot)

    # Mean & Standard Deviation Across the Seeds (ddof=1: Sample SD, Since 3 Seeds are a Sample)
    means = table.groupby("model")[list(METRICS)].mean()
    std_devs = table.groupby("model")[list(METRICS)].std(ddof=1)

    # Baseline to Beat: Accuracy from Always Guessing Whichever Class is More Common
    bleached_share = test["label"].mean()
    majority_class_accuracy = max(bleached_share, 1 - bleached_share)

    lines = ["# Test results", "",
             f"{len(test)} test images from {test['site'].nunique()} survey sites. "
             f"Always guessing the larger class would score {majority_class_accuracy:.1%} accuracy.", "",
             "| Model | Accuracy, mean ± SD | Macro F1, mean ± SD |", "|---|---|---|"]

    # Results Table: One Row per Model
    for model, model_name in MODELS.items():
        cells = [f"{means.loc[model, metric]:.3f} ± {std_devs.loc[model, metric]:.3f}"
                 for metric in METRICS]
        lines.append(f"| {model_name} | {cells[0]} | {cells[1]} |")

    lines += ["", "| Comparison | Accuracy difference, 95% CI | Macro F1 difference, 95% CI |",
              "|---|---|---|"]

    # Uncertainty Table: One Row per Comparison
    for model, compared_to in COMPARISONS:
        cells = []
        for metric_number, metric in enumerate(METRICS):
            # Difference on Each Resampled Test Set; the Middle 95% of Them is the Interval
            differences = resampled_scores[model][:, metric_number] - resampled_scores[compared_to][:, metric_number]
            low, high = np.percentile(differences, [2.5, 97.5])
            mean_difference = means.loc[model, metric] - means.loc[compared_to, metric]
            cells.append(f"{mean_difference:+.3f} [{low:+.3f}, {high:+.3f}]")
        lines.append(f"| {MODELS[model]} − {MODELS[compared_to]} | {cells[0]} | {cells[1]} |")

    lines += ["", "SD is the spread across training seeds. Each CI is a paired percentile "
              f"bootstrap ({n_boot:,} resamples of whole {cluster}s, metrics averaged over "
              "seeds); it covers uncertainty from the test images, not from retraining. "
              "If a CI includes 0, the data do not show a clear difference. That is not "
              "proof that the two models are equal."]
    return table, "\n".join(lines) + "\n"


# metrics.png: One Dot per Seed & a Line at the Mean, for Each Model & Metric
def plot_metrics(table, path):
    figure, panels = plt.subplots(1, 2, figsize=(9, 2.8), sharey=True, layout="constrained")

    # Start the Axis a Little Below the Lowest Score, Rounded Down to a Multiple of 0.05
    axis_start = np.floor((table[list(METRICS)].min().min() - 0.02) * 20) / 20
    axis_end = min(1.0, table[list(METRICS)].max().max() + 0.03)

    for panel, metric in zip(panels, METRICS):
        for row_position, model in enumerate(MODELS):
            scores = table.loc[table["model"] == model, metric]
            mean_score = scores.mean()
            # One Dot per Seed
            panel.plot(scores, [row_position] * len(scores), "o", markersize=9, color=COLORS[model],
                       markeredgecolor="white", markeredgewidth=1.5, zorder=3)
            # Short Vertical Line at the Mean, Labelled Above
            panel.plot([mean_score] * 2, [row_position - 0.28, row_position + 0.28],
                       color="#191919", linewidth=2, zorder=2)
            panel.annotate(f"{mean_score:.3f}", (mean_score, row_position - 0.32), ha="center",
                           va="bottom", color="#191919", fontsize=9)

        panel.set_title(metric, loc="left", fontsize=11)
        panel.set_xlim(axis_start, axis_end)
        panel.set_yticks(range(len(MODELS)), MODELS.values())
        panel.set_ylim(len(MODELS) - 0.4, -0.75)  # Reversed, So the First Model is on Top
        panel.grid(axis="x", color="#e6e6e6", linewidth=0.8)
        panel.spines[["top", "right", "left"]].set_visible(False)
        panel.tick_params(length=0, colors="#666666")

    figure.supxlabel("Dots are individual seeds; the line is their mean. Axis does not start at 0.",
                     fontsize=9, color="#666666")
    figure.savefig(path, dpi=200)
    plt.close(figure)


# confusion.png: One 2x2 Grid per Model, Averaged Over Seeds
def plot_confusion(table, path):
    figure, panels = plt.subplots(1, 3, figsize=(9, 4.1), layout="constrained")

    for panel, (model, model_name) in zip(panels, MODELS.items()):
        # Average Counts Over the Seeds, Arranged as [[TN, FP], [FN, TP]]
        mean_counts = table.loc[table["model"] == model, list(OUTCOMES)].mean()
        grid = mean_counts.to_numpy().reshape(2, 2)
        # Share Within Each Actual Class (Each Row Adds Up to 100%)
        share = grid / grid.sum(axis=1, keepdims=True)

        panel.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for actual in range(2):
            for predicted in range(2):
                # White Text on Dark Squares, Dark Text on Light Ones
                text_color = "white" if share[actual, predicted] > 0.55 else "#191919"
                panel.text(predicted, actual,
                           f"{share[actual, predicted]:.0%}\n{grid[actual, predicted]:.0f} images",
                           ha="center", va="center", color=text_color)

        panel.set_title(model_name, fontsize=11)
        panel.set_xticks([0, 1], ["Healthy", "Bleached"])
        panel.set_yticks([0, 1], ["Healthy", "Bleached"], rotation=90, va="center")
        panel.set_xlabel("Predicted")
        panel.tick_params(length=0)
        panel.spines[:].set_visible(False)

    panels[0].set_ylabel("Actual")
    figure.suptitle("Average over seeds; percentages are within each actual class",
                    fontsize=9, color="#666666")
    figure.savefig(path, dpi=200)
    plt.close(figure)


# Run Everything & Save the Results
def main(pred_dir=PRED_DIR, results_dir=RESULTS_DIR, seeds=3, n_boot=10_000, cluster="site"):
    # Load & Check the Prediction Files
    test, probabilities = load_predictions(pred_dir, seeds_expected=seeds)
    
    # Score Every Run & Build the Summary Tables
    table, text = summarise(test, probabilities, n_boot, cluster)

     # Make the results/ Folder if It Doesn't Exist Yet
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

     # Save the Per-Run Scores (Rounded to 4 Decimals) & the Summary
    table.to_csv(results_dir / "metrics_by_seed.csv", index=False, float_format="%.4f")
    (results_dir / "summary.md").write_text(text, encoding="utf-8")
    
    # Save the Two Plots
    plot_metrics(table, results_dir / "metrics.png")
    plot_confusion(table, results_dir / "confusion.png")
    
    # Return the Summary Text
    return text


if __name__ == "__main__":
    # Read the Command-Line Options, Then Run
    parser = argparse.ArgumentParser(description="Score the test predictions and estimate uncertainty.")
    parser.add_argument("--pred-dir", default=PRED_DIR, help="folder with the prediction files")
    parser.add_argument("--results-dir", default=RESULTS_DIR, help="folder to save results in")
    parser.add_argument("--seeds", type=int, default=3, help="runs expected per model")
    parser.add_argument("--cluster", choices=("site", "photo"), default="site", help="what the bootstrap resamples (default: whole survey sites)")
    args = parser.parse_args()
    main(args.pred_dir, args.results_dir, args.seeds, cluster=args.cluster)
    print(f"Wrote summary.md, metrics_by_seed.csv and plots to {args.results_dir}")
