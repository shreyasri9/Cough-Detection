import os
import torch
import numpy as np
from torch.utils.data import Dataset
from utils import preprocess_audio

class MelDataset(Dataset):
    """
    Loads mel-spectrograms dynamically for train/val/test.
    Folder structure:
        data/train/classname/*.wav
        data/val/classname/*.wav
        data/test/classname/*.wav
    """
    def __init__(self, root_dir, classes):
        self.root_dir = root_dir
        self.classes = classes
        self.files = []

        for cls in classes:
            cls_dir = os.path.join(root_dir, cls)
            if not os.path.isdir(cls_dir):
                print(f"[WARN] Missing folder: {cls_dir}")
                continue

            for f in os.listdir(cls_dir):
                if f.lower().endswith((".wav", ".mp3", ".m4a", ".ogg", ".flac", ".aac", ".webm")):
                    self.files.append((os.path.join(cls_dir, f), cls))

        print(f"Loaded {len(self.files)} audio files from {root_dir}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        file_path, cls = self.files[idx]

        mel = preprocess_audio(file_path)       # → [1, freq, time]
        mel = torch.tensor(mel, dtype=torch.float32)

        label = self.classes.index(cls)

        return mel, label
