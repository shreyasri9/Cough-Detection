import os
import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from dataset import MelDataset
from model import AudioResNet
from config import CLASSES, TRAIN_DIR, VAL_DIR, BATCH_SIZE, LR, EPOCHS

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using:", device)

# Datasets
train_ds = MelDataset(TRAIN_DIR, CLASSES)
val_ds = MelDataset(VAL_DIR, CLASSES)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

# Model
model = AudioResNet(num_classes=len(CLASSES)).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)

best_val_acc = 0

for epoch in range(1, EPOCHS + 1):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    print(f"\nEpoch {epoch}/{EPOCHS}:")
    for mel, label in tqdm(train_loader):
        mel, label = mel.to(device), label.to(device)

        optimizer.zero_grad()
        output = model(mel)
        loss = criterion(output, label)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        _, pred = torch.max(output, 1)
        correct += (pred == label).sum().item()
        total += label.size(0)

    train_acc = correct / total * 100
    print(f"Train Loss: {total_loss:.3f} | Train Acc: {train_acc:.2f}%")

    # Validation
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for mel, label in val_loader:
            mel, label = mel.to(device), label.to(device)
            output = model(mel)
            _, pred = torch.max(output, 1)
            correct += (pred == label).sum().item()
            total += label.size(0)

    val_acc = correct / total * 100
    print(f"Val Acc: {val_acc:.2f}%")

    # Save best model
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), "models/best_model.pth")
        print("🔥 Saved new best model!")

print("\nTraining finished!")
