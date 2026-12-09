from dataset import CountryDataset
from model_from_scratch import get_scratch_model
from model import DEVICE, TRANSFORM
import random
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset


# Training configuration
DATA_PATH = "data/train"
MAX_EPOCHS = 50
BATCH_SIZE = 32
VALIDATION_SPLIT = 0.30
LEARNING_RATE = 0.001
PATIENCE = 8
SEED = 42

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def split_dataset(dataset,validation_split=0.30):
    country_indices = {}
    for i, (label, _) in enumerate(dataset):
        country_indices.setdefault(int(label.argmax()), []).append(i)

    train_indices, val_indices = [], []
    for indices in country_indices.values():
        indices = [indices[i] for i in torch.randperm(len(indices)).tolist()]

        split = round(len(indices) * validation_split)
        train_indices += indices[split:]
        val_indices += indices[:split]

    return Subset(dataset, train_indices), Subset(dataset, val_indices)

def main():
    set_seed(SEED)
    print(f"Using device: {DEVICE}")
    # Initialize model
    model = get_scratch_model().to(DEVICE)

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )
    # Load dataset
    dataset = CountryDataset(
        path=DATA_PATH,
        transform=TRANSFORM
    )
    print(f"Total images: {len(dataset)}")

    if len(dataset) == 0:
        raise RuntimeError("No training images were found.")

    train_dataset, val_dataset = split_dataset(dataset)

    print(f"Training images: {len(train_dataset)}")
    print(f"Validation images: {len(val_dataset)}")
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    for epoch in range(MAX_EPOCHS):

 #training

        model.train()

        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for labels, images in train_loader:
            images = images.to(DEVICE)
            # Convert one-hot labels to class indices
            labels = labels.argmax(dim=1).to(DEVICE)
            optimizer.zero_grad()
            predictions = model(images)
            loss = criterion(predictions, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            predicted_classes = predictions.argmax(dim=1)
            train_correct += (predicted_classes == labels).sum().item()
            train_total += labels.size(0)
        train_loss /= len(train_loader)
        train_accuracy = train_correct / train_total

        #evaluating the model

        model.eval()

        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():

            for labels, images in val_loader:

                images = images.to(DEVICE)
                labels = labels.argmax(dim=1).to(DEVICE)
                predictions = model(images)
                loss = criterion(predictions, labels)
                val_loss += loss.item()
                predicted_classes = predictions.argmax(dim=1)
                val_correct += (predicted_classes == labels).sum().item()
                val_total += labels.size(0)

        val_loss /= len(val_loader)
        val_accuracy = val_correct / val_total

        print(
            f"Epoch {epoch + 1}/{MAX_EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_accuracy:.4f}"
        )

#picking the best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            torch.save({
                "model": model.state_dict(),
                "epoch": epoch + 1,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy
            }, "scratch_weights.pt")
            print("  Best model saved!")
        else:
            epochs_without_improvement += 1
        # Early stopping
        if epochs_without_improvement >= PATIENCE:
            print("Early stopping triggered.")
            break
    print("\nTraining finished.")
    print(f"Best validation loss: {best_val_loss:.4f}")
if __name__ == "__main__":
    main()
