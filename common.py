"""Names, paths and helpers shared by every script in the project."""
import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent

SPLIT_DIR = ROOT / "splits"
LISTING = SPLIT_DIR / "dataset_files.csv"  # every file in the dataset, with its content hash
PRED_DIR = ROOT / "predictions"
RESULTS_DIR = ROOT / "results"

# Hugging Face Website Routes
DATA_DIR = ROOT / "data" / "noaa"
REPO = "NMFS-OSI/NOAA-PIFSC-ESD-CORAL-Bleaching-Dataset"
REVISION = "8175d66ef0346795ace415b8b3950ee612ae1463"

LABELS = {"CORAL": 0, "CORAL_BL": 1}       # 1 = bleached
SPLITS = ("train", "val", "test")
SPLIT_SIZES = {"train": 3500, "val": 750, "test": 750}

MODELS = {
    "cnn": "Small CNN baseline",
    "cnn_aug": "Small CNN + augmentation",
    "resnet18": "Pretrained ResNet18",
}


def parse_name(path):
    """Return (photo, site, year) for a dataset path.

    The last number in a filename identifies the patch; everything before it
    identifies the source photo. The four naming styles in the dataset are:
        MAI-B4037_2019_20_17001         site MAI-B4037
        GUA-2751_2022_A_09_2042         site GUA-2751
        LIS4014A_2_2014_11906           site LIS4014A
        LaehouShallow2015IMG_2714_7646  site LaehouShallow2015
    """
    stem = Path(path).stem
    photo, _, patch = stem.rpartition("_")
    if not photo or not patch.isdigit():
        raise ValueError(f"Unrecognised filename: {path}")
    site = photo.split("IMG")[0] if "IMG" in photo else photo.split("_")[0]
    year = re.search(r"(?<!\d)(20[12]\d)(?=_|IMG|$)", photo)
    if not site or not year:
        raise ValueError(f"Unrecognised filename: {path}")
    return photo, site, int(year[1])


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
