import os
import json
import numpy as np
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix

from predict import run_inference
from config import CLASSES, TEST_DIR

# --------------------------------------------------------
# Validate test directory
# --------------------------------------------------------
if not os.path.isdir(TEST_DIR):
    print(f"Test directory not found at: {TEST_DIR}")
    print("Make sure your test data is organized as data/test/<class>/*.wav")
    exit()

print("Scanning test dataset...")
y_true = []
y_pred = []

# --------------------------------------------------------
# Run inference on the test dataset
# --------------------------------------------------------
files = []
for label in CLASSES:
    class_dir = os.path.join(TEST_DIR, label)
    if not os.path.isdir(class_dir):
        continue
    for f in os.listdir(class_dir):
        if f.lower().endswith((".wav", ".mp3", ".m4a", ".webm", ".ogg", ".aac")):
            files.append((label, os.path.join(class_dir, f)))

print(f"Found {len(files)} test files — running inference...")

for true_label, path in tqdm(files):
    try:
        result = run_inference(path, return_cam=False)
        y_true.append(true_label)
        y_pred.append(result["predicted_class"])
    except Exception as e:
        print("Error:", path, e)

# --------------------------------------------------------
# Compute metrics
# --------------------------------------------------------
report = classification_report(
    y_true, y_pred, labels=CLASSES, output_dict=True
)

conf_mat = confusion_matrix(
    y_true, y_pred, labels=CLASSES
).tolist()

# --------------------------------------------------------
# Save full evaluation JSON
# --------------------------------------------------------
out_path = "predictions/evaluation_report_full.json"
os.makedirs("predictions", exist_ok=True)

with open(out_path, "w") as f:
    json.dump({
        "labels": CLASSES,
        "y_true": y_true,
        "y_pred": y_pred,
        "classification_report": report,
        "confusion_matrix": conf_mat
    }, f, indent=2)

print(f"\nSaved FULL evaluation report → {out_path}")
