import argparse

from pathlib import Path
from time import perf_counter

from PIL import Image

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from check_splits import check_splits
from common import DATA_DIR, RESULTS_DIR, SPLIT_DIR, read_csv, write_csv
from models import build_resnet18, build_small_cnn


#Prep images for each model + split
def build_transforms(model_name, split):
    steps = []

    #Flip + rotate: augmented CNN
    if model_name == "cnn_aug" and split == "train":
        steps += [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
        ]

    #Turn images into numbers + use ImageNet normalization
    steps += [
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
    ]
    return transforms.Compose(steps)


#Read one image + its label from Brandon's CSV
class CoralImages(Dataset):
    def __init__(self, model_name, split):
        self.rows = read_csv(SPLIT_DIR / f"{split}.csv")
        self.transform = build_transforms(model_name, split)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(DATA_DIR / row["path"]) as image:
            image = self.transform(image.convert("RGB"))
        return image, int(row["label"])


#Group images into batches, shuffle training only
def build_loader(model_name, split, batch_size=32):
    images = CoralImages(model_name, split)
    return DataLoader(images, batch_size=batch_size, shuffle=(split == "train"))


#One pass through the images, return loss, accuracy + macro F1
def run_epoch(model, loader, loss_fn, optimizer=None):
    training = optimizer is not None
    model.train(training)
    device = next(model.parameters()).device
    total_loss = 0.0
    confusion = torch.zeros((2, 2), dtype=torch.long, device=device)
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        #Only update weights during training
        with torch.set_grad_enabled(training):
            if training:
                optimizer.zero_grad()
            scores = model(images)
            loss = loss_fn(scores, labels)
            if training:
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * len(labels)
        predictions = scores.argmax(dim=1)
        correct += (predictions == labels).sum().item()

        #Rows = actual class, columns = prediction
        for actual in (0, 1):
            for predicted in (0, 1):
                confusion[actual, predicted] += (
                    (labels == actual) & (predictions == predicted)
                ).sum()
        total += len(labels)

    if total == 0:
        raise ValueError("No images in this loader")
    #Average F1 for healthy + bleached coral
    correct_per_class = confusion.diag()
    actual_per_class = confusion.sum(dim=1)
    predicted_per_class = confusion.sum(dim=0)
    class_f1 = 2 * correct_per_class / (actual_per_class + predicted_per_class).clamp(min=1)
    return total_loss / total, correct / total, class_f1.mean().item()


#Train, check validation, save progress each epoch
def train_model(
    model, train_loader, val_loader, epochs, learning_rate, log_path, model_name, seed
):
    if epochs < 1:
        raise ValueError("Train for at least one epoch")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    history = []
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    weights_path = log_path.with_name(log_path.stem + "_best.pt")
    best_f1 = -1.0

    #Wait for the GPU, then start the timer
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = perf_counter()

    for epoch in range(1, epochs + 1):
        train_loss, train_accuracy, _ = run_epoch(model, train_loader, loss_fn, optimizer)
        val_loss, val_accuracy, val_f1 = run_epoch(model, val_loader, loss_fn)

        #Keep the weights with the best validation F1
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), weights_path)

        #Save a row each epoch so we can plot it later
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "val_macro_f1": val_f1,
        }
        history.append(row)
        #Brandon's CSV helper from common.py
        write_csv(log_path, history, list(row))
        print(
            f"Epoch {epoch}/{epochs} | "
            f"train loss {train_loss:.4f}, accuracy {train_accuracy:.4f} | "
            f"val loss {val_loss:.4f}, accuracy {val_accuracy:.4f}, F1 {val_f1:.4f}",
            flush=True,
        )

    #Use the best version for predictions
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.eval()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    runtime = perf_counter() - start

    #One small settings file for this run
    settings = {
        "model": model_name,
        "learning_rate": learning_rate,
        "batch_size": train_loader.batch_size,
        "epochs": epochs,
        "seed": seed,
        "optimizer": "AdamW",
        "weight_decay": optimizer.param_groups[0]["weight_decay"],
        "runtime_seconds": runtime,
    }
    settings_path = log_path.with_name(log_path.stem + "_settings.csv")
    write_csv(settings_path, [settings], list(settings))
    return history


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run our coral model experiments")
    parser.add_argument("action", choices=["tune"])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    tune_models(epochs=args.epochs, batch_size=args.batch_size)
