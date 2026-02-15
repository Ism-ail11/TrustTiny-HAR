from datasets.uci_har import load_uci_har
from datasets.wisdm_ar import load_wisdm_ar
from datasets.pamap2 import load_pamap2

def load_dataset(cfg):
    root = cfg["data"]["root"]
    name = cfg["data"]["dataset"]
    win = float(cfg["data"].get("window_sec", 1.0))
    overlap = float(cfg["data"].get("overlap", 0.5))
    hz = cfg["data"].get("target_hz", None)

    if name == "uci_har":
        return load_uci_har(root)
    if name == "wisdm_ar":
        return load_wisdm_ar(root, window_sec=win, overlap=overlap, target_hz=int(hz or 20))
    if name == "pamap2":
        return load_pamap2(root, window_sec=win, overlap=overlap, target_hz=int(hz or 100), download_full=False)
    raise ValueError(f"Unknown dataset: {name}")
