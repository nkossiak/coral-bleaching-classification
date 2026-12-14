# Coral bleaching classification

Compare a small CNN, the same CNN with augmentation, and pretrained ResNet18 on 5,000 NOAA coral image patches.

## Reproduce the experiment

Run these commands from the repository root on Windows PowerShell with Python 3.12 and an NVIDIA GPU. The dataset download needs internet access. The version of the NOAA dataset is fixed in `common.py`. Training uses the GPU when CUDA is available and otherwise runs on the CPU.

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

`make_splits.py` writes the 3,500 / 750 / 750 site-separated split lists. `tune` tries two learning rates per model using seed 0 and saves the chosen rates in `results/tuning/selected_settings.csv`. `train` uses those settings for seeds 1, 2, and 3, saving the best validation weights and learning curves under `results/final/`. `predict` uses those nine checkpoints to write `predictions/<model>_seed<n>.csv`, including `prob_bleached`. `evaluate.py` writes the test scores, paired site-bootstrap intervals, and plots to `results/`. `review_errors.py` writes contact sheets and `results/errors/misclassified.csv`; add review notes to that CSV by hand.

The split lists, original prediction CSVs, and training logs are also committed, so `evaluate.py` can be rerun without training. The model checkpoints are local outputs and must be regenerated with `tune` and `train` for a fresh prediction run. GPU results may differ slightly across machines even with the same seeds.
