# Stop training if the splits are wrong or leak into each other.
#   python check_splits.py            # check the split files
#   python check_splits.py --images   # also check every image is present and intact

# The training script should run this first:
#   from check_splits import check_splits
#   check_splits(images=True)

import argparse
import hashlib
from pathlib import Path

from common import (DATA_DIR, LABELS, SPLIT_DIR, SPLIT_SIZES, SPLITS, parse_name, read_csv)

# Use this to Prep File Hash to be Like Hugging Face and Compare it
def file_hash(path, like):
    # Read File as Raw Bytes
    data = Path(path).read_bytes()

    # If LFS (HuggingFace Standard)
    if len(like) == 64:
        # Return as readable hex
        return hashlib.sha256(data).hexdigest()
    
    # Else it is likely SHA-1, Return as readable hex
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


# Check the Split Files Before Training; Stops the Program with a List of Problems if Anything is Wrong
def check_splits(images=False, split_dir=SPLIT_DIR, data_dir=DATA_DIR):
    problems = []

    # Load train.csv, val.csv & test.csv into {split_name: [rows]}
    splits = {split_name: read_csv(Path(split_dir) / f"{split_name}.csv") for split_name in SPLITS}

    # Check Each Split One by One
    for split, rows in splits.items():

        # Is the Split Size Correct?
        if len(rows) != SPLIT_SIZES[split]:
            problems.append(f"{split} has {len(rows)} patches, expected {SPLIT_SIZES[split]}")

        # Are Any Images Listed Twice?
        if len({row["path"] for row in rows}) != len(rows):
            problems.append(f"{split} lists some patches twice")

        # Check Each Image in the Split
        for row in rows:
            # Recreate File Path (Instead of Reading an Editable .csv)
            row["photo"], row["site"], _ = parse_name(row["path"])
            label_folder = row["path"].split("/")[1]

            # Does Label Match the Folder?
            if int(row["label"]) != LABELS[label_folder]:
                problems.append(f"wrong label for {row['path']}")

            # If run with --images: Is the Image Downloaded & Identical to NOAA's Copy?
            if images:
                file = Path(data_dir) / row["path"]

                if not file.exists():
                    problems.append(f"missing image {file}")

                elif file_hash(file, row["hash"]) != row["hash"]:
                    problems.append(f"image differs from NOAA's copy: {file}")

    # Leak Check: No Two Splits May Share a File, Photo, Site or Identical Image
    for reference_split, checked_split in (("train", "val"), ("train", "test"), ("val", "test")):

        for key in ("path", "photo", "site", "hash"):
            # Values Found in Both Splits (& Keeps Only What's in Both Sets)
            shared = ({row[key] for row in splits[reference_split]}
                      & {row[key] for row in splits[checked_split]})

            if shared:
                problems.append(f"{reference_split} and {checked_split} share {len(shared)} {key} value(s), "
                                f"e.g. {sorted(shared)[0]}")

    # If Problem Detected: Show the First 10, Say How Many More, & Stop Training
    if problems:
        more = f"\n  ...and {len(problems) - 10} more" if len(problems) > 10 else ""
        raise RuntimeError("Split check FAILED:\n  " + "\n  ".join(problems[:10]) + more)

    # Green Light!
    print("Split check passed: no photo, site or identical image is shared between splits"
          + (", and all images are intact." if images else "."))

if __name__ == "__main__":
    # The Help Text Used to Come from the Docstring, Which is Now Comments, So it's Written Here
    parser = argparse.ArgumentParser(description="Stop training if the splits are wrong or leak into each other.")
    parser.add_argument("--images", action="store_true")
    check_splits(images=parser.parse_args().images)
