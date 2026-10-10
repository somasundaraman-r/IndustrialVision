
from pathlib import Path
import copy
import hashlib
import json
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms, models
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
)

# ---------------- Configuration ----------------
DATA_DIR = Path("data/organized")
OUTPUT_DIR = Path("outputs/finetune")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 6
LEARNING_RATE = 1e-4
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")

if not DATA_DIR.exists():
    raise FileNotFoundError(f"Dataset folder not found: {DATA_DIR}")

# ---------------- Transforms ----------------
weights = models.ResNet18_Weights.DEFAULT
mean = weights.transforms().mean
std = weights.transforms().std

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15),
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
])

eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
])

# ImageFolder discovers class labels and file paths.
base_dataset = datasets.ImageFolder(DATA_DIR)
classes = base_dataset.classes
targets = np.array(base_dataset.targets)
indices = np.arange(len(base_dataset))

if len(classes) != 6:
    print(f"Warning: expected 6 classes; found {len(classes)}: {classes}")

# ---------------- Duplicate-aware stratified split: 70/15/15 ----------------
# Group byte-identical images so no duplicate crosses dataset partitions.
hash_to_indices = {}

for index, (image_path, label) in enumerate(base_dataset.samples):
    digest = hashlib.sha256(Path(image_path).read_bytes()).hexdigest()
    hash_to_indices.setdefault(digest, []).append(index)

groups = list(hash_to_indices.values())

# Each duplicate group must have a single class label.
for group in groups:
    group_labels = {int(targets[index]) for index in group}
    if len(group_labels) != 1:
        raise ValueError(
            f"Identical image files have conflicting class labels: "
            f"{[base_dataset.samples[index][0] for index in group]}"
        )

group_labels = np.array([targets[group[0]] for group in groups])
group_ids = np.arange(len(groups))

train_group_ids, remaining_group_ids = train_test_split(
    group_ids,
    test_size=0.30,
    random_state=SEED,
    stratify=group_labels,
)

val_group_ids, test_group_ids = train_test_split(
    remaining_group_ids,
    test_size=0.50,
    random_state=SEED,
    stratify=group_labels[remaining_group_ids],
)

def expand_groups(selected_group_ids):
    return np.array(
        sorted(index for group_id in selected_group_ids for index in groups[group_id]),
        dtype=int,
    )

train_idx = expand_groups(train_group_ids)
val_idx = expand_groups(val_group_ids)
test_idx = expand_groups(test_group_ids)

# Confirm every image appears exactly once and no duplicate group crosses splits.
split_by_index = {}
for split_name, split_indices in [
    ("train", train_idx),
    ("validation", val_idx),
    ("test", test_idx),
]:
    for index in split_indices:
        if index in split_by_index:
            raise ValueError(f"Image index {index} appears in multiple splits.")
        split_by_index[index] = split_name

for group in groups:
    assigned_splits = {split_by_index[index] for index in group}
    if len(assigned_splits) != 1:
        raise ValueError(
            f"Duplicate group crosses splits: "
            f"{[base_dataset.samples[index][0] for index in group]}"
        )

print(f"Unique image groups: {len(groups)}")
print(f"Exact duplicate groups: {sum(len(group) > 1 for group in groups)}")
print(
    f"Dataset sizes ? train: {len(train_idx)}, "
    f"validation: {len(val_idx)}, test: {len(test_idx)}"
)

class TransformedSubset(Dataset):
    """Apply a split-specific transform without changing other splits."""

    def __init__(self, dataset, indices, transform):
        self.dataset = dataset
        self.indices = list(indices)
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        image, label = self.dataset[self.indices[index]]
        if self.transform is not None:
            image = self.transform(image)
        return image, label


train_dataset = TransformedSubset(base_dataset, train_idx, train_transform)
val_dataset = TransformedSubset(base_dataset, val_idx, eval_transform)
test_dataset = TransformedSubset(base_dataset, test_idx, eval_transform)

train_loader = DataLoader(
    train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0
)
val_loader = DataLoader(
    val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
)
test_loader = DataLoader(
    test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
)

print(f"Classes: {classes}")
print(
    f"Dataset sizes â€” train: {len(train_dataset)}, "
    f"validation: {len(val_dataset)}, test: {len(test_dataset)}"
)

# Save the exact split for reproducibility.
split_rows = []
for split_name, split_indices in [
    ("train", train_idx),
    ("validation", val_idx),
    ("test", test_idx),
]:
    for index in split_indices:
        split_rows.append({
            "image_path": str(base_dataset.samples[index][0]),
            "label": classes[base_dataset.samples[index][1]],
            "split": split_name,
        })

pd.DataFrame(split_rows).to_csv(OUTPUT_DIR / "data_split.csv", index=False)

# ---------------- Model ----------------

model = models.resnet18(weights=weights)

# Freeze the early feature extractor.
for parameter in model.parameters():
    parameter.requires_grad = False

# Fine-tune the final residual block and classification head.
for parameter in model.layer4.parameters():
    parameter.requires_grad = True

model.fc = nn.Linear(model.fc.in_features, len(classes))
model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(
    [
        {"params": model.layer4.parameters(), "lr": 1e-5},
        {"params": model.fc.parameters(), "lr": 1e-4},
    ],
    weight_decay=1e-4,
)

# ---------------- Training and validation ----------------
history = []
best_val_f1 = -1.0
best_state = None

for epoch in range(EPOCHS):
    model.train()
    train_loss_sum = 0.0
    train_correct = 0
    train_count = 0

    for images, labels in train_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad(set_to_none=True)

        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        train_loss_sum += loss.item() * labels.size(0)
        train_correct += (outputs.argmax(1) == labels).sum().item()
        train_count += labels.size(0)

    model.eval()
    val_loss_sum = 0.0
    val_true, val_pred = [], []

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss_sum += loss.item() * labels.size(0)
            val_true.extend(labels.cpu().numpy())
            val_pred.extend(outputs.argmax(1).cpu().numpy())

    train_loss = train_loss_sum / train_count
    train_acc = train_correct / train_count
    val_loss = val_loss_sum / len(val_dataset)
    val_acc = accuracy_score(val_true, val_pred)
    val_f1 = f1_score(val_true, val_pred, average="macro")

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_accuracy": train_acc,
        "validation_loss": val_loss,
        "validation_accuracy": val_acc,
        "validation_macro_f1": val_f1,
    })

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"train loss: {train_loss:.4f} | "
        f"train acc: {train_acc:.4f} | "
        f"val loss: {val_loss:.4f} | "
        f"val acc: {val_acc:.4f} | "
        f"val macro-F1: {val_f1:.4f}"
    )

    if val_f1 > best_val_f1:
        best_val_f1 = val_f1
        best_state = copy.deepcopy(model.state_dict())
        torch.save(
            {
                "model_state_dict": best_state,
                "classes": classes,
                "image_size": IMAGE_SIZE,
                "model_name": "ResNet18",
            },
            OUTPUT_DIR / "best_resnet18.pth",
        )

# Save training history.
history_df = pd.DataFrame(history)
history_df.to_csv(OUTPUT_DIR / "training_history.csv", index=False)

# ---------------- Final test evaluation ----------------
if best_state is None:
    raise RuntimeError("Training did not produce a model checkpoint.")

model.load_state_dict(best_state)
model.eval()

test_true, test_pred = [], []
with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(DEVICE)
        outputs = model(images)
        test_true.extend(labels.numpy())
        test_pred.extend(outputs.argmax(1).cpu().numpy())

test_accuracy = accuracy_score(test_true, test_pred)
test_macro_f1 = f1_score(test_true, test_pred, average="macro")
report = classification_report(
    test_true,
    test_pred,
    labels=list(range(len(classes))),
    target_names=classes,
    output_dict=True,
    zero_division=0,
)

print("\nFinal test results")
print(f"Test accuracy: {test_accuracy:.4f}")
print(f"Test macro-F1: {test_macro_f1:.4f}")
print(classification_report(
    test_true,
    test_pred,
    labels=list(range(len(classes))),
    target_names=classes,
    zero_division=0,
))

with open(OUTPUT_DIR / "classification_report.json", "w", encoding="utf-8") as file:
    json.dump(report, file, indent=2)

metrics = {
    "model": "ResNet-18 (pretrained; fine-tuned layer4 and classification head)",
    "dataset": "NEU-DET organized image dataset",
    "seed": SEED,
    "image_size": IMAGE_SIZE,
    "epochs": EPOCHS,
    "best_validation_macro_f1": best_val_f1,
    "test_accuracy": test_accuracy,
    "test_macro_f1": test_macro_f1,
    "classes": classes,
    "split_sizes": {
        "train": len(train_dataset),
        "validation": len(val_dataset),
        "test": len(test_dataset),
    },
}
with open(OUTPUT_DIR / "metrics.json", "w", encoding="utf-8") as file:
    json.dump(metrics, file, indent=2)

# Confusion matrix
cm = confusion_matrix(
    test_true, test_pred, labels=list(range(len(classes)))
)
display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
fig, ax = plt.subplots(figsize=(10, 8))
display.plot(ax=ax, xticks_rotation=45, colorbar=False)
ax.set_title("NEU-DET Test Confusion Matrix")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=200)
plt.close(fig)

# Training curves
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(history_df["epoch"], history_df["train_loss"], label="Train")
axes[0].plot(history_df["epoch"], history_df["validation_loss"], label="Validation")
axes[0].set_title("Loss by Epoch")
axes[0].set_xlabel("Epoch")
axes[0].legend()

axes[1].plot(history_df["epoch"], history_df["train_accuracy"], label="Train")
axes[1].plot(history_df["epoch"], history_df["validation_accuracy"], label="Validation")
axes[1].set_title("Accuracy by Epoch")
axes[1].set_xlabel("Epoch")
axes[1].legend()

fig.tight_layout()
fig.savefig(OUTPUT_DIR / "training_curves.png", dpi=200)
plt.close(fig)

print(f"\nTraining complete. Results saved to: {OUTPUT_DIR.resolve()}")
