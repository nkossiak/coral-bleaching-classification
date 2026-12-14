# Run to Download Data to DATA_DIR in common.py

# HuggingFace Library: snapshot_download Safe to Rerun on Partial Download
from huggingface_hub import snapshot_download

# See common.py
from common import DATA_DIR, REPO, REVISION

# Only Download if This Script is Run
if __name__ == "__main__":
    snapshot_download(REPO, repo_type = "dataset", revision = REVISION, local_dir = DATA_DIR)
    print(f"Images have been downloaded to {DATA_DIR}")
