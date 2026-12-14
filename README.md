# Coral bleaching classification

We compare a small CNN, that CNN with augmentation, and pretrained ResNet18 on 5,000 NOAA coral images.

Run these from the repo folder in PowerShell (Python 3.12, NVIDIA GPU):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe download_data.py
.\.venv\Scripts\python.exe make_splits.py
.\.venv\Scripts\python.exe check_splits.py --images
.\.venv\Scripts\python.exe experiments.py tune
.\.venv\Scripts\python.exe experiments.py train
.\.venv\Scripts\python.exe experiments.py predict
.\.venv\Scripts\python.exe evaluate.py
.\.venv\Scripts\python.exe review_errors.py
```

The dataset version and seeds are fixed in the code. Scores and plots go in `results/`. The saved prediction CSVs are already in `predictions/`, so you can run `evaluate.py` on its own. To make new predictions, run training first; model weights are not in GitHub.
