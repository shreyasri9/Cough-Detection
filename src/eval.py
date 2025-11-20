"""
Evaluate test set and show classification report
"""
import torch
from dataset import CoughDataset
from model import AudioResNet
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

CLASSES = [
    "asthma","bronchial","copd",
    "covid_negative","covid_positive",
    "covid_unknown","healthy","pneumonia"
]

test_ds = CoughDataset("data/test", CLASSES)
test_loader = torch.utils.data.DataLoader(test_ds, batch_size=16, num_workers=0)

model = AudioResNet(num_classes=len(CLASSES))
model.load_state_dict(torch.load("models/best_model.pth", map_location="cpu"))
model.eval()

preds, trues = [], []
with torch.no_grad():
    for x, y in test_loader:
        out = model(x)
        p = out.argmax(dim=1).numpy()
        preds.extend(p.tolist())
        trues.extend(y.numpy().tolist())

print(classification_report(trues, preds, target_names=CLASSES, digits=4))
print("\nConfusion matrix:\n", confusion_matrix(trues, preds))
