import argparse

import torch

from check_splits import check_splits
from common import PRED_DIR, RESULTS_DIR, read_csv, write_csv
from models import build_resnet18, build_small_cnn
from train import build_loader, train_model


#Try 2 learning rates per model, choose using validation only
def tune_models(epochs=15, batch_size=32):
    check_splits(images=True)
    seed = 0
    cnn_rates = (0.001, 0.0003)
    rates = {
        "cnn": cnn_rates,
        "cnn_aug": cnn_rates,
        "resnet18": (0.0003, 0.0001),
    }
    builders = {
        "cnn": build_small_cnn,
        "cnn_aug": build_small_cnn,
        "resnet18": build_resnet18,
    }
    trials = []
    scores = {}
    output_dir = RESULTS_DIR / "tuning"

    for name, build_model in builders.items():
        scores[name] = {}
        for learning_rate in rates[name]:
            #Same starting seed for each tuning run
            torch.manual_seed(seed)
            model = build_model()
            train_loader = build_loader(name, "train", batch_size)
            val_loader = build_loader(name, "val", batch_size)
            log_path = output_dir / f"{name}_lr{learning_rate}_seed{seed}.csv"
            history = train_model(
                model, train_loader, val_loader, epochs, learning_rate,
                log_path, name, seed,
            )
            best_f1 = max(row["val_macro_f1"] for row in history)
            scores[name][learning_rate] = best_f1
            trial = {
                "model": name,
                "learning_rate": learning_rate,
                "val_macro_f1": best_f1,
            }
            trials.append(trial)
            write_csv(output_dir / "trials.csv", trials, list(trial))

    #Pick one shared rate for both CNNs so we can compare augmentation
    best_cnn_rate = max(
        cnn_rates,
        key=lambda rate: (scores["cnn"][rate] + scores["cnn_aug"][rate]) / 2,
    )
    best_resnet_rate = max(scores["resnet18"], key=scores["resnet18"].get)
    chosen_rates = {
        "cnn": best_cnn_rate,
        "cnn_aug": best_cnn_rate,
        "resnet18": best_resnet_rate,
    }
    selected = []
    for name, learning_rate in chosen_rates.items():
        selected.append({
            "model": name,
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "epochs": epochs,
            "tuning_seed": seed,
        })
        print(f"Selected {name}: learning rate {learning_rate}", flush=True)
    write_csv(output_dir / "selected_settings.csv", selected, list(selected[0]))
    return selected


#Train each model 3 times with the settings we chose
def train_models():
    check_splits(images=True)
    settings = read_csv(RESULTS_DIR / "tuning" / "selected_settings.csv")
    builders = {
        "cnn": build_small_cnn,
        "cnn_aug": build_small_cnn,
        "resnet18": build_resnet18,
    }

    for row in settings:
        name = row["model"]
        for seed in (1, 2, 3):
            #Fresh start each time, seed 0 was just for tuning
            torch.manual_seed(seed)
            model = builders[name]()
            train_loader = build_loader(name, "train", int(row["batch_size"]))
            val_loader = build_loader(name, "val", int(row["batch_size"]))
            log_path = RESULTS_DIR / "final" / f"{name}_seed{seed}.csv"
            print(f"Training {name}, seed {seed}", flush=True)
            train_model(
                model, train_loader, val_loader, int(row["epochs"]),
                float(row["learning_rate"]), log_path, name, seed,
            )


#Use each run's best weights on the same test images
def predict_models():
    check_splits(images=True)
    settings = read_csv(RESULTS_DIR / "tuning" / "selected_settings.csv")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    builders = {
        "cnn": build_small_cnn,
        "cnn_aug": build_small_cnn,
        "resnet18": build_resnet18,
    }

    for row in settings:
        name = row["model"]
        loader = build_loader(name, "test", int(row["batch_size"]))
        for seed in (1, 2, 3):
            weights_path = RESULTS_DIR / "final" / f"{name}_seed{seed}_best.pt"
            model = builders[name]().to(device)
            model.load_state_dict(
                torch.load(weights_path, map_location=device, weights_only=True)
            )
            model.eval()
            predictions = []
            probabilities = []

            #Just predict, no weight updates
            with torch.no_grad():
                for images, _ in loader:
                    scores = model(images.to(device))
                    predictions.extend(scores.argmax(dim=1).cpu().tolist())
                    probabilities.extend(scores.softmax(dim=1)[:, 1].cpu().tolist())

            #Test loader keeps Brandon's CSV order
            rows = []
            for image, prediction, probability in zip(
                loader.dataset.rows, predictions, probabilities, strict=True
            ):
                rows.append({
                    "path": image["path"],
                    "label": int(image["label"]),
                    "prediction": prediction,
                    "prob_bleached": probability,
                    "model": name,
                    "seed": seed,
                })
            output_path = PRED_DIR / f"{name}_seed{seed}.csv"
            write_csv(output_path, rows, list(rows[0]))
            print(f"Saved {len(rows)} predictions: {output_path.name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run our coral model experiments")
    parser.add_argument("action", choices=["tune", "train", "predict"])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.action == "tune":
        tune_models(epochs=args.epochs, batch_size=args.batch_size)
    elif args.action == "train":
        train_models()
    else:
        predict_models()
