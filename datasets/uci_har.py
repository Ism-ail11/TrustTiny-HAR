import os
import zipfile
import numpy as np
from utils.io import download
from datasets.common import HarDataset

UCI_HAR_URL = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"

def _read_txt(path: str) -> np.ndarray:
    return np.loadtxt(path)

def load_uci_har(root: str) -> HarDataset:
    os.makedirs(root, exist_ok=True)
    zip_path = os.path.join(root, "uci_har.zip")
    download(UCI_HAR_URL, zip_path)

    extract_dir = os.path.join(root, "UCI_HAR_Dataset")
    if not os.path.exists(extract_dir):
        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(extract_dir)

    base = os.path.join(extract_dir, "UCI HAR Dataset")
    train_dir = os.path.join(base, "train", "Inertial Signals")
    test_dir  = os.path.join(base, "test",  "Inertial Signals")

    def load_split(split_dir: str, split_base: str):
        acc, gyr = [], []
        for axis in ["x", "y", "z"]:
            acc.append(_read_txt(os.path.join(split_dir, f"body_acc_{axis}_{split_base}.txt")))
            gyr.append(_read_txt(os.path.join(split_dir, f"body_gyro_{axis}_{split_base}.txt")))
        acc = np.stack(acc, axis=-1)  # [N,128,3]
        gyr = np.stack(gyr, axis=-1)  # [N,128,3]
        X = np.concatenate([acc, gyr], axis=-1).astype(np.float32)

        y = _read_txt(os.path.join(base, split_base, f"y_{split_base}.txt")).astype(int).reshape(-1) - 1
        subj = _read_txt(os.path.join(base, split_base, f"subject_{split_base}.txt")).astype(int).reshape(-1)
        return X, y.astype(np.int64), subj.astype(np.int64)

    Xtr, ytr, str_ = load_split(train_dir, "train")
    Xte, yte, ste  = load_split(test_dir, "test")

    X = np.concatenate([Xtr, Xte], axis=0)
    y = np.concatenate([ytr, yte], axis=0)
    subject = np.concatenate([str_, ste], axis=0)

    label_lines = open(os.path.join(base, "activity_labels.txt"), "r", encoding="utf-8").read().strip().splitlines()
    label_names = [ln.split()[1] for ln in label_lines]

    return HarDataset(X=X, y=y, subject=subject, label_names=label_names, fs=50)
