import os
import tarfile
import numpy as np
import pandas as pd

from utils.io import download
from utils.windowing import sliding_windows
from datasets.common import HarDataset

WISDM_AR_TGZ = "https://www.cis.fordham.edu/wisdm/includes/datasets/latest/WISDM_ar_latest.tar.gz"

_LABELS = ["Walking","Jogging","Upstairs","Downstairs","Sitting","Standing"]
_LABEL_TO_ID = {k:i for i,k in enumerate(_LABELS)}

def load_wisdm_ar(root: str, window_sec: float = 1.0, overlap: float = 0.5, target_hz: int = 20) -> HarDataset:
    os.makedirs(root, exist_ok=True)
    tgz = os.path.join(root, "wisdm_ar_latest.tar.gz")
    download(WISDM_AR_TGZ, tgz)

    extract_dir = os.path.join(root, "WISDM_AR")
    if not os.path.exists(extract_dir):
        os.makedirs(extract_dir, exist_ok=True)
        with tarfile.open(tgz, "r:gz") as t:
            t.extractall(extract_dir)

    raw_path = None
    for root_, _, files in os.walk(extract_dir):
        for f in files:
            if f.lower().endswith(".txt") and "raw" in f.lower() and "wisdm" in f.lower():
                raw_path = os.path.join(root_, f)
                break
        if raw_path:
            break
    if raw_path is None:
        raise FileNotFoundError("Could not locate WISDM raw file after extraction.")

    df = pd.read_csv(raw_path, header=None, names=["user","activity","ts","x","y","z"])
    df["z"] = df["z"].astype(str).str.replace(";", "", regex=False)
    for c in ["x","y","z"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna()
    df = df[df["activity"].isin(_LABEL_TO_ID.keys())]
    df["y"] = df["activity"].map(_LABEL_TO_ID).astype(int)

    win = int(round(target_hz * window_sec))
    step = max(1, int(round(win * (1.0 - overlap))))

    Xs, ys, subs = [], [], []
    for user_id, g in df.groupby("user"):
        x = g[["x","y","z"]].to_numpy(dtype=np.float32)
        y = g["y"].to_numpy(dtype=np.int64)
        if len(x) < win:
            continue
        Xw, yw = sliding_windows(x, y, win=win, step=step)
        Xs.append(Xw)
        ys.append(yw)
        subs.append(np.full((len(yw),), int(user_id), dtype=np.int64))

    X = np.concatenate(Xs, axis=0)
    y = np.concatenate(ys, axis=0)
    subject = np.concatenate(subs, axis=0)
    return HarDataset(X=X, y=y, subject=subject, label_names=_LABELS, fs=target_hz)
