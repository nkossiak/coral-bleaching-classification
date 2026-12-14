#   Find the Images Each Model Gets Wrong, for the Misclassification Review
#   Writes to results/errors/: misclassified.csv (fill in the `reason` column by hand)
#   and one contact sheet of images per model and error type.
#
#   python review_errors.py           # build the review sheet and contact sheets
#   python review_errors.py --tally   # count the reasons you filled in

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Draw Plots Straight to Files, No Window Needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from common import DATA_DIR, MODELS, PRED_DIR, RESULTS_DIR
from evaluate import BLEACHED_THRESHOLD, load_predictions

# Reasons You Can Type in the `reason` Column
REASONS = ("lighting", "focus", "mixed", "label", "unclear")
# An Image Counts as a Model's Error When More Than This Share of Its Seeds Got It Wrong (2 of 3)
ERROR_SHARE = 0.5
# Most Images Shown on One Contact Sheet
SHEET_LIMIT = 20

# Find the Images Each Model Got Wrong, Sorted with the Most Confident Mistakes First
def collect_errors(test, probabilities):
    true_labels = test["label"].to_numpy()
    model_tables = []

    for model, seed_runs in probabilities.items():
        # One Row per Seed, One Column per Image
        prob_by_seed = np.stack(list(seed_runs.values()))
        wrong = (prob_by_seed >= BLEACHED_THRESHOLD) != true_labels

        # Add This Model's Results as New Columns on a Copy of the Test Table
        model_table = test.assign(model=model,
                                  seeds_wrong=wrong.sum(axis=0),        # How Many Seeds Got It Wrong
                                  error_rate=wrong.mean(axis=0),        # Same, as a Share (e.g. 2/3)
                                  mean_prob_bleached=prob_by_seed.mean(axis=0).round(3))

        # Name the Mistake: a Bleached Image Predicted Healthy is Missed; a Healthy One is a False Alarm
        model_table["error"] = np.where(model_table["label"] == 1, "missed bleaching", "false alarm")
        model_tables.append(model_table)

    everything = pd.concat(model_tables, ignore_index=True)

    # Keep Only Images Most of the Seeds Got Wrong
    errors = everything[everything["error_rate"] > ERROR_SHARE].copy()

    # Confidence: How Far the Average Probability is from the 0.5 Cut-Off (0 = Unsure, 0.5 = Certain)
    errors["confidence"] = (errors["mean_prob_bleached"] - BLEACHED_THRESHOLD).abs()

    # Group by Model & Error Type, Most Confident Mistakes First
    return errors.sort_values(["model", "error", "confidence"], ascending=[True, True, False])


# Save a Picture Sheet of Mistakes, 5 per Row, in the Order Given (Most Confident First)
def contact_sheet(rows, title, path, data_dir, limit=SHEET_LIMIT):
    rows = rows.head(limit)
    columns = 5
    grid_rows = -(-len(rows) // columns)  # Divide & Round Up: 12 Images -> 3 Rows

    figure, panels = plt.subplots(grid_rows, columns, figsize=(10, 2.35 * grid_rows + 0.5),
                                  squeeze=False, layout="constrained")

    # Hide Every Panel's Axes, So Unused Panels in the Last Row Stay Blank
    for panel in panels.flat:
        panel.axis("off")

    # One Image per Panel, Labelled with Its Name & the Model's Average Probability of Bleached
    for panel, row in zip(panels.flat, rows.itertuples()):
        with Image.open(Path(data_dir) / row.path) as image:
            panel.imshow(image.convert("RGB"))
        panel.set_title(f"{Path(row.path).stem}\nP(bleached) = {row.mean_prob_bleached:.2f}", fontsize=7)

    figure.suptitle(title, fontsize=11)
    figure.savefig(path, dpi=150)
    plt.close(figure)


# Run the Review & Write Everything to results/errors/
def review(pred_dir=PRED_DIR, results_dir=RESULTS_DIR, data_dir=DATA_DIR, seeds=3):
    errors_dir = Path(results_dir) / "errors"
    sheet = errors_dir / "misclassified.csv"

    # Never Overwrite a Sheet That May Hold Reasons You Typed In
    if sheet.exists():
        raise FileExistsError(f"{sheet} already exists and may hold your reasons. "
                              "Rename or delete it to build a new one.")

    test, probabilities = load_predictions(pred_dir, seeds_expected=seeds)
    errors = collect_errors(test, probabilities)
    errors_dir.mkdir(parents=True, exist_ok=True)

    # Save the Review Sheet, with Empty `reason` & `notes` Columns to Fill In
    sheet_columns = ["model", "error", "path", "site", "seeds_wrong", "mean_prob_bleached"]
    errors[sheet_columns].assign(reason="", notes="").to_csv(sheet, index=False)

    # Delete Old Contact Sheets, So None are Left from an Earlier Run
    for old_image in errors_dir.glob("*.png"):
        old_image.unlink()

    # One Contact Sheet per Model & Error Type, e.g. cnn_missed_bleaching.png
    for (model, error), rows in errors.groupby(["model", "error"]):
        title = f"{MODELS[model]}: {error} ({min(len(rows), SHEET_LIMIT)} of {len(rows)})"
        file_name = f"{model}_{error.replace(' ', '_')}.png"
        contact_sheet(rows, title, errors_dir / file_name, data_dir)

    return errors


# Count the Reasons You Filled In, per Model & Error Type
def tally(results_dir=RESULTS_DIR):
    sheet = pd.read_csv(Path(results_dir) / "errors" / "misclassified.csv",
                        dtype=str, keep_default_na=False)

    # Ignore Stray Spaces & Capitals, So " Lighting" Counts as "lighting"
    sheet["reason"] = sheet["reason"].str.strip().str.lower()

    # Stop on Any Reason Not in the List (Usually a Typo)
    unknown = set(sheet["reason"]) - set(REASONS) - {""}
    if unknown:
        raise ValueError(f"Unknown reason(s) {sorted(unknown)}; use {', '.join(REASONS)}")

    # Count Blanks as "not reviewed", Then Count Each Reason (Rows) per Model & Error (Columns)
    sheet["reason"] = sheet["reason"].replace("", "not reviewed")
    return pd.crosstab(sheet["reason"], [sheet["model"], sheet["error"]],
                       margins=True, margins_name="total")


if __name__ == "__main__":
    # Read the Command-Line Options, Then Run the Review or the Tally
    parser = argparse.ArgumentParser(
        description="Find the images each model gets wrong, for the misclassification review.")
    parser.add_argument("--tally", action="store_true", help="count the reasons you filled in")
    parser.add_argument("--pred-dir", default=PRED_DIR, help="folder with the prediction files")
    parser.add_argument("--results-dir", default=RESULTS_DIR, help="folder to save results in")
    parser.add_argument("--seeds", type=int, default=3, help="runs expected per model")
    args = parser.parse_args()

    if args.tally:
        print(tally(args.results_dir).to_string())
    else:
        found = review(args.pred_dir, args.results_dir, seeds=args.seeds)
        print(f"{len(found)} errors to review in {Path(args.results_dir) / 'errors'}")
