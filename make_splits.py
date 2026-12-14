# Builds Leak-Free Splits with Isolated Survey Sites
# Creates Splits in train.csv, val.csv, test.csv with a overlap_report.txt 
# Needs only thedataset's file listing, not the images. 
# Result is Same Every Run Currently (Sorting & Set Randomization Seed)

import json
import random
import re
import urllib.request
from collections import Counter, defaultdict

# See common.py
from common import (LABELS, LISTING, REPO, REVISION, SPLIT_DIR, SPLIT_SIZES, SPLITS, parse_name, read_csv, write_csv)

# Keep Randomization Consistant
SEED = 4715
# Leave Out the All Healthy Data from 2022 & 2023
LAST_YEAR = 2019
# Keep the Sites More Evenly Represented in the Evaluation Set
MAX_EVAL_SITE = 200

# Added for Report Printout
OVERLAP_DIMENSIONS = (
    ("photo", "source photo"),
    ("site", "survey site"),
    ("hash", "identical image"),
)

# Create a .csv with Columns for File Name & Hash
def fetch_listing():
    url = (f"https://huggingface.co/api/datasets/{REPO}/tree/{REVISION}""?recursive=true&limit=1000")
    
    rows = []

    # While there are still more pages
    while url:
        with urllib.request.urlopen(url) as response:
            
            for item in json.load(response):
                # Follow File Structure for Images on Huggingface
                if item["type"] == "file" and item["path"].count("/") == 2:
                    # Grab Hash (Backups if not LFS)
                    digest = (item.get("lfs") or {}).get("oid") or item["oid"]
                    # Add Path & Hash
                    rows.append({"path": item["path"], "hash": digest})
            # Find Next Page
            nxt = re.search(r'<([^>]+)>;\s*rel="next"', response.headers.get("Link") or "")
            # End the Loop Catch
            url = nxt and nxt[1]
    # Sort & Save for Consistency
    write_csv(LISTING, sorted(rows, key=lambda r: r["path"]), ["path", "hash"])

# Turn dataset_files.csv into a List of Patches
def load_patches():
    # Create dataset_files.csv if Not Already Done
    if not LISTING.exists():
        fetch_listing()

    patches = []

    # Create Patches List with Relavant Data from dataset_files.csv
    for row in read_csv(LISTING):
        noaa_split, label_name, _ = row["path"].split("/")
        photo, site, year = parse_name(row["path"])
        # Add a Dictionary to the List Per Patch
        patches.append({"path":         row["path"], 
                        "label":        LABELS[label_name], 
                        "photo":        photo,
                        "site":         site, 
                        "year":         year, 
                        "noaa_split":   noaa_split,
                        "hash":         row["hash"]})

    return patches

# Return a List of Three Overlap Summaries
def overlap(splits, data_point2_compare):
    overlap_report = []

    # Compare Each Pair of Splits
    for reference_split, duplicateChecked_split in (("train", "val"), ("train", "test"), ("val", "test")):

        # Pull the Patch Data from the Splits
        ref_items = splits[reference_split]
        target_items = splits[duplicateChecked_split]

        # Pull Reference Data to Compare
        ref_keys = {item[data_point2_compare] for item in ref_items}
        # List of Checked Split Matches to Ref Data Point
        matching_items = [item for item in target_items if item[data_point2_compare] in ref_keys]

        # Count of Unique Matched Data Points
        unique_overlap_count = len({item[data_point2_compare] for item in matching_items})
        # Count of Matched Data Points (Duplicate's Included)
        total_hit_count = len(matching_items)

        # Matched Data Event Report
        overlap_report.append({
            "reference_split":          reference_split,
            "duplicateChecked_split":   duplicateChecked_split,
            "unique_overlaps":          unique_overlap_count,
            "total_hits":               total_hit_count,
            "target_total":             len(target_items),
        })

    return overlap_report

# Assigns Entire Sites to Either val, test, or train splits
def assign_sites(patches, quota, rng):
    # Fancy Counter Dictionary
    sites = defaultdict(Counter)

    # Add Site if Not Present & Count if label is Healthy (0) or Bleached (1)
    for patch in patches:
        sites[patch["site"]][patch["label"]] += 1

    # Sort Pre-Randomize to Keep Consistency
    order = sorted(sites)
    rng.shuffle(order)

    # Running Count for How Many Healthy & Bleached Images are Assigned to val or test
    filled = {"val": Counter(), "test": Counter()}

    # Helper Function to Find Percent Complete of a Split's Goal, Targeting the Least Complete coral_health
    def fill(split):
        return min(filled[split][coral_health] / quota[split][coral_health] for coral_health in (0, 1))

    owner = {}

    for site in order:
        # Pick the Least Full Between test & val
        split = min(("test", "val"), key=fill)

        # If a Site has More than MAX Images or Test & Val Are Already Full, Send to Training
        if sites[site].total() > MAX_EVAL_SITE or fill(split) >= 1:
            owner[site] = "train"

        # Else Add it!
        else:
            owner[site] = split
            filled[split] += sites[site]
    
    return owner

# Build the Train, Evaluation, & Testing Splits, Return Dictionary {SPLIT_NAME: [PATCHES]}
def build_splits(patches):
    # Randomize Consistently
    rng = random.Random(SEED)
    # Remove Newer Patches (They Were All Healthy and From Different Places)
    patches = [patch for patch in patches if patch["year"] <= LAST_YEAR]
    # Percent of Bleached Images
    bleached = sum(patch["label"] for patch in patches) / len(patches)

    quota = {}
    # Figure out How Many Bleached & Healthy Images Needed per Split
    for split_name, split_size in SPLIT_SIZES.items():
        bleached_needed = round(split_size * bleached)
        healthy_needed = split_size - bleached_needed
        quota[split_name] = {1: bleached_needed, 0: healthy_needed}
    
    # Assign Which Split Owns Which Site
    owner = assign_sites(patches, quota, rng)
    
    splits = {}
    for split in SPLITS:
        
        chosen = []

        # Snag All the Patches Whose Site is Assigned to this Split
        for label in (0, 1):
            pool = [patch for patch in patches if owner[patch["site"]] == split and patch["label"] == label]
            
            # Prevent Smaller than Planned Splits
            if len(pool) < quota[split][label]:
                raise RuntimeError(f"Not enough class {label} patches for {split}")
            
            # Pick Number Needed at "Random"
            chosen += rng.sample(pool, quota[split][label])
        
        # Sort for Consistency
        splits[split] = sorted(chosen, key=lambda p: p["path"])
    return splits

# Print a Little Report in the Console & Return It as Text
def print_report(original, ours):
    lines = []

    # Compare the Dataset Splits Between NOAA and Ours
    for title, splits in (("NOAA's original splits", original), ("Our splits", ours)):
        lines.append(f"\n=== {title} ===")

        # Summarize Patch Counts, Class Balance, Unique Groups, & Top-Site Share Per Split
        for split in SPLITS:
            rows = splits[split]
            total = len(rows)
            
            # Recall that Healthy = 0, Bleached = 1
            bleached = sum(patch["label"] for patch in rows)
            healthy = total - bleached
            
            # A Set Here Doesn't Count Duplicates
            photos = len({patch["photo"] for patch in rows})
            sites = len({patch["site"] for patch in rows})
            
            # Find Largest Site
            top = Counter(patch["site"] for patch in rows).most_common(1)[0][1]
            
            lines.append(
                f"  {split}: {total} patches | healthy={healthy}, bleached={bleached} | "
                f"photos={photos}, sites={sites}, largest_site={top} ({top / total:.0%})"
            )

        # Check for Overlap
        for key, label in OVERLAP_DIMENSIONS:
            for row in overlap(splits, key):
                hits = row["total_hits"]
                total_count = row["target_total"]
                lines.append(
                    f"  {row['reference_split']} -> {row['duplicateChecked_split']} "
                    f"({label}): {row['unique_overlaps']} shared, {hits}/{total_count} ({hits / total_count:.1%})"
                )

    # Show in the Console & Return the Text so main() Can Save It
    text = "\n".join(lines) + "\n"
    print(text, end="")
    return text


def main():
    # Create Patch Dictionary List
    patches = load_patches()
    # Get NOAA's Split Version
    original = {split: [patch for patch in patches if patch["noaa_split"] == split] for split in SPLITS}
    # Build Our Own, Better Version...
    ours = build_splits(patches)

    # Create a .csv of Our Split
    for split, rows in ours.items():
        write_csv(SPLIT_DIR / f"{split}.csv",
                  [{k: r[k] for k in ("path", "label", "photo", "site", "hash")} for r in rows],
                  ["path", "label", "photo", "site", "hash"])

    # Print Outcomes & Save Them
    text = print_report(original, ours)
    (SPLIT_DIR / "overlap_report.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
