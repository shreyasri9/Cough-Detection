"""
Merge your respiratory + covid folders into a clean data/train,val,test layout.
80/10/10 split, convert to 16k mono WAV via pydub.
Edit RESP_PATH and COVID_PATH if needed.
"""
import os
from pathlib import Path
import random
from pydub import AudioSegment

RESP_PATH = r"C:/Users/shrey/Downloads/respiratory/Asthma Detection Dataset Version 2/Asthma Detection Dataset Version 2"
COVID_PATH = r"C:/Users/shrey/Downloads/covid real/cleaned_data"
OUT_ROOT = Path("data")
SAMPLE_RATE = 16000
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1
RANDOM_SEED = 42

CLASS_MAP = {
    "asthma": "asthma",
    "Bronchial": "bronchial",
    "bronchial": "bronchial",
    "copd": "copd",
    "healthy": "healthy",
    "pneumonia": "pneumonia",
    "Positive": "covid_positive",
    "Negative": "covid_negative",
    "Unknown": "covid_unknown"
}

ALLOWED_EXT = (".wav", ".mp3", ".m4a", ".flac", ".ogg", ".webm", ".aac", ".mp4")

def gather_files(root):
    files = []
    root = Path(root)
    for entry in root.iterdir():
        if not entry.is_dir():
            continue
        mapped = CLASS_MAP.get(entry.name)
        if not mapped:
            continue
        for f in entry.rglob("*"):
            if f.is_file() and f.suffix.lower() in ALLOWED_EXT:
                files.append((str(f), mapped))
    return files

def ensure_wav(src_path, dst_path):
    dst_path = Path(dst_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    audio = AudioSegment.from_file(src_path)
    audio = audio.set_frame_rate(SAMPLE_RATE).set_channels(1)
    audio.export(dst_path, format="wav")

def write_split(split_name, items):
    for idx, (src, label) in enumerate(items):
        dst = OUT_ROOT / split_name / label / f"{Path(src).stem}_{idx}.wav"
        try:
            ensure_wav(src, dst)
        except Exception as e:
            print("Failed convert:", src, "->", e)

def main():
    random.seed(RANDOM_SEED)
    OUT_ROOT.mkdir(exist_ok=True)
    files = gather_files(RESP_PATH) + gather_files(COVID_PATH)
    by_class = {}
    for f, lbl in files:
        by_class.setdefault(lbl, []).append(f)

    print("Found per-class counts (raw):")
    for k, v in by_class.items():
        print(f"  {k}: {len(v)}")

    train_items, val_items, test_items = [], [], []
    for lbl, flist in by_class.items():
        random.shuffle(flist)
        n = len(flist)
        n_train = int(n * TRAIN_RATIO)
        n_val = int(n * VAL_RATIO)
        train = flist[:n_train]
        val = flist[n_train:n_train + n_val]
        test = flist[n_train + n_val:]
        train_items += [(f, lbl) for f in train]
        val_items += [(f, lbl) for f in val]
        test_items += [(f, lbl) for f in test]

    print("Writing files to data/ ...")
    write_split("train", train_items)
    write_split("val", val_items)
    write_split("test", test_items)

    print("\nFinal counts:")
    for split in ["train", "val", "test"]:
        print(f"Split: {split}")
        for d in (OUT_ROOT / split).iterdir():
            if d.is_dir():
                print(f"  {d.name}: {len(list(d.glob('*.wav')))}")

if __name__ == "__main__":
    main()
