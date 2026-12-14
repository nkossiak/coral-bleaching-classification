import torch
from torch import nn
from torchvision import transforms

from common import write_csv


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


#One pass through the images, return loss + accuracy
def run_epoch(model, loader, loss_fn, optimizer=None):
    training = optimizer is not None
    model.train(training)
    device = next(model.parameters()).device
    total_loss = 0.0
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
        correct += (scores.argmax(dim=1) == labels).sum().item()
        total += len(labels)

    if total == 0:
        raise ValueError("No images in this loader")
    return total_loss / total, correct / total


#Train, check validation, save progress each epoch
def train_model(model, train_loader, val_loader, epochs, learning_rate, log_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    history = []

    for epoch in range(1, epochs + 1):
        train_loss, train_accuracy = run_epoch(model, train_loader, loss_fn, optimizer)
        val_loss, val_accuracy = run_epoch(model, val_loader, loss_fn)

        #Save a row each epoch so we can plot it later
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
        }
        history.append(row)
        #Brandon's CSV helper from common.py
        write_csv(log_path, history, list(row))
        print(
            f"Epoch {epoch}/{epochs} | "
            f"train loss {train_loss:.4f}, accuracy {train_accuracy:.4f} | "
            f"val loss {val_loss:.4f}, accuracy {val_accuracy:.4f}",
            flush=True,
        )

    return history
