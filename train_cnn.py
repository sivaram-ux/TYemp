# train_cnn.py
"""
Train a small CNN to classify 64 chess tiles.
Drop this into the same folder that contains:
 - tiles_raw/        (tile images)
 - labels.csv        (filename,label)
It will save:
 - tile_cnn_best.pth
 - class_labels.json
"""
import os
import csv
import json
from collections import Counter
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms as transforms
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import random
import numpy as np

# ---------------- CONFIG ----------------
TILE_DIR = 'tiles_raw'
LABELS_CSV = 'labels.csv'
MODEL_SAVE_PATH = 'tile_cnn_best.pth'
CLASS_MAP_PATH = 'class_labels.json'
IMG_SIZE = 64
BATCH_SIZE = 32         # Lower to 16 if CPU is slow
EPOCHS = 5
LEARNING_RATE = 1e-3
NUM_WORKERS = int(os.environ.get("NUM_WORKERS", "2"))  # set env var to override; set 0 if errors
SEED = 42
# ----------------------------------------

def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

class ChessTileDataset(Dataset):
    def __init__(self, filenames, labels, label_to_idx, transform=None):
        self.filenames = filenames
        self.labels = labels
        self.label_to_idx = label_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        path = os.path.join(TILE_DIR, self.filenames[idx])
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing tile: {path}")
        with Image.open(path) as img:
            img = img.convert('RGB')
            if self.transform:
                img = self.transform(img)
        label_idx = self.label_to_idx[self.labels[idx]]
        return img, label_idx

class TinyCNN(nn.Module):
    def __init__(self, num_classes, img_size=IMG_SIZE):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
        )
        final_feat = 128 * (img_size // 8) * (img_size // 8)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(final_feat, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

def load_labels(csv_path):
    filenames, labels = [], []
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            filenames.append(row['filename'])
            labels.append(row['label'])
    return filenames, labels

def build_dataloaders(filenames, labels, label_to_idx, batch_size, num_workers):
    # stratified split
    X_train, X_val, y_train, y_val = train_test_split(
        filenames, labels, test_size=0.2, random_state=SEED, stratify=labels
    )

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
        transforms.RandomRotation(5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ])
    val_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ])

    train_ds = ChessTileDataset(X_train, y_train, label_to_idx, transform=train_transform)
    val_ds   = ChessTileDataset(X_val,   y_val,   label_to_idx, transform=val_transform)

    # Weighted sampler to address imbalance
    counts = Counter(y_train)
    unique_labels = sorted(set(y_train + y_val))
    class_counts = [counts.get(lbl, 0) for lbl in unique_labels]  # aligned with label list to be built outside
    # Build sample weights based on label_to_idx mapping
    class_weights = {lbl: 1.0 / counts[lbl] if counts[lbl] > 0 else 0.0 for lbl in counts}
    sample_weights = [class_weights[y] for y in y_train]
    try:
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
    except Exception:
        sampler = None

    # DataLoaders
    if sampler is not None:
        train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=num_workers)
    else:
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)

    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, len(train_ds), len(val_ds)

def try_train(num_workers=NUM_WORKERS):
    # Seed
    seed_everything()

    # Basic checks
    if not os.path.exists(TILE_DIR):
        raise RuntimeError(f"Tile directory not found: {TILE_DIR}")
    if not os.path.exists(LABELS_CSV):
        raise RuntimeError(f"Labels CSV not found: {LABELS_CSV}")

    filenames, labels = load_labels(LABELS_CSV)
    if len(filenames) == 0:
        raise RuntimeError("No entries found in labels.csv")

    unique_labels = sorted(set(labels))
    # Ensure label_to_idx ordering is stable
    label_to_idx = {lbl: i for i, lbl in enumerate(unique_labels)}
    idx_to_label = {i: lbl for lbl, i in label_to_idx.items()}

    # Save class map
    with open(CLASS_MAP_PATH, 'w') as f:
        json.dump({"label_to_idx": label_to_idx, "idx_to_label": idx_to_label}, f, indent=2)
    print(f"Saved class map to {CLASS_MAP_PATH} ({len(unique_labels)} classes)")

    # Build loaders (may raise if num_workers causes issues)
    train_loader, val_loader, train_n, val_n = build_dataloaders(filenames, labels, label_to_idx, BATCH_SIZE, num_workers)
    print(f"Train samples: {train_n}  Val samples: {val_n}  Num workers: {num_workers}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    model = TinyCNN(num_classes=len(unique_labels), img_size=IMG_SIZE).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=3, factor=0.5)

    best_val_acc = 0.0
    best_epoch = -1

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        loop = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS} train", leave=False)
        for imgs, targets in loop:
            imgs = imgs.to(device)
            targets = targets.to(device)

            outputs = model(imgs)
            loss = criterion(outputs, targets)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * imgs.size(0)
            preds = outputs.argmax(dim=1)
            running_correct += (preds == targets).sum().item()
            running_total += imgs.size(0)
            loop.set_postfix(loss=running_loss / running_total, acc=100 * running_correct / running_total)

        train_loss = running_loss / running_total
        train_acc = 100 * running_correct / running_total

        # Validation
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for imgs, targets in val_loader:
                imgs = imgs.to(device)
                targets = targets.to(device)
                outputs = model(imgs)
                loss = criterion(outputs, targets)
                val_loss += loss.item() * imgs.size(0)
                preds = outputs.argmax(dim=1)
                correct += (preds == targets).sum().item()
                total += imgs.size(0)

        val_loss = val_loss / total if total > 0 else 0.0
        val_acc = 100 * correct / total if total > 0 else 0.0
        scheduler.step(val_loss)

        print(f"Epoch {epoch}/{EPOCHS} | Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | Val Loss: {val_loss:.4f} Acc: {val_acc:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            torch.save({
                'epoch': epoch,
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'label_map': label_to_idx,
            }, MODEL_SAVE_PATH)
            print(f"++ New best model saved (val_acc={val_acc:.2f}%)")

    print(f"Training complete. Best val acc: {best_val_acc:.2f}% at epoch {best_epoch}")

if __name__ == "__main__":
    # Try with configured NUM_WORKERS; if DataLoader worker errors occur, fall back to 0 and rerun once.
    try:
        try_train(num_workers=NUM_WORKERS)
    except RuntimeError as e:
        msg = str(e)
        # common cause: DataLoader multiprocessing / spawn issues on macOS
        print("RuntimeError during training:", msg)
        if NUM_WORKERS != 0:
            print("Retrying with num_workers=0 (single-process data loading).")
            try:
                try_train(num_workers=0)
            except Exception as e2:
                print("Retry with num_workers=0 also failed. Full error:")
                raise
        else:
            raise
