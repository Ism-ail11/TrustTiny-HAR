import os
import zipfile
import numpy as np

from utils.io import download
from utils.windowing import sliding_windows
from datasets.common import HarDataset

PAMAP2_ZIP_URL = "https://archive.ics.uci.edu/static/public/231/pamap2+physical+activity+monitoring.zip"

ACTIVITY_MAP = {
    1: "lying",
    2: "sitting",
    3: "standing",
    4: "walking",
    5: "running",
    6: "cycling",
    12: "ascending_stairs",
    13: "descending_stairs",
    16: "vacuum_cleaning",
    17: "ironing",
    24: "rope_jumping",
}
LABELS = list(ACTIVITY_MAP.values())
LABEL_TO_ID = {name:i for i,name in enumerate(LABELS)}

def load_pamap2(root: str, window_sec: float = 1.0, overlap: float = 0.5, target_hz: int = 100, download_full: bool = False) -> HarDataset:
    os.makedirs(root, exist_ok=True)
    extract_dir = os.path.join(root, "PAMAP2_Dataset")
    if not os.path.exists(extract_dir):
        if not download_full:
            raise FileNotFoundError(
                "PAMAP2 not found. Place extracted PAMAP2_Dataset under data/ "
                "or set download_full=True (large download)."
            )
        zip_path = os.path.join(root, "pamap2.zip")
        download(PAMAP2_ZIP_URL, zip_path)
        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(root)

    protocol_dir = os.path.join(extract_dir, "Protocol")
    if not os.path.exists(protocol_dir):
        raise FileNotFoundError("Expected PAMAP2_Dataset/Protocol folder.")

    win = int(round(target_hz * window_sec))
    step = max(1, int(round(win * (1.0 - overlap))))

    Xs, ys, subs = [], [], []
    for fn in sorted(os.listdir(protocol_dir)):
        if not fn.endswith(".dat"):
            continue
        subj = int("".join([c for c in fn if c.isdigit()]) or "0")
        arr = np.loadtxt(os.path.join(protocol_dir, fn))
        act = arr[:,1].astype(int)
        # hand IMU: acc16g cols 4-6 and gyro cols 10-12 (1-indexed in doc)
        Xraw = np.concatenate([arr[:,3:6], arr[:,9:12]], axis=1).astype(np.float32)
        yraw = np.full((len(act),), -1, dtype=np.int64)
        for aid, name in ACTIVITY_MAP.items():
            yraw[act == aid] = LABEL_TO_ID[name]
        mask = yraw >= 0
        Xraw, yraw = Xraw[mask], yraw[mask]
        if len(Xraw) < win:
            continue
        Xw, yw = sliding_windows(Xraw, yraw, win=win, step=step)
        Xs.append(Xw); ys.append(yw)
        subs.append(np.full((len(yw),), subj, dtype=np.int64))

    X = np.concatenate(Xs, axis=0)
    y = np.concatenate(ys, axis=0)
    subject = np.concatenate(subs, axis=0)
    return HarDataset(X=X, y=y, subject=subject, label_names=LABELS, fs=target_hz)
