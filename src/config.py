import os

# 8-class classification
CLASSES = [
    "asthma",
    "bronchial",
    "copd",
    "covid_negative",
    "covid_positive",
    "covid_unknown",
    "healthy",
    "pneumonia",
]

# Dataset paths
DATA_DIR = "data"

TRAIN_DIR = os.path.join(DATA_DIR, "train")
VAL_DIR   = os.path.join(DATA_DIR, "val")
TEST_DIR  = os.path.join(DATA_DIR, "test")

# Training hyperparameters
BATCH_SIZE = 8
LR = 1e-4
EPOCHS = 20

# Where trained models will be saved
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pth")
LAST_MODEL_PATH = os.path.join(MODEL_DIR, "last_model.pth")
