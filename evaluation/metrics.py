import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, average_precision_score

def ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == y).astype(np.float32)
    bins = np.linspace(0.0, 1.0, n_bins+1)
    out = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i+1]
        m = (conf >= lo) & (conf < hi if i < n_bins-1 else conf <= hi)
        if m.any():
            out += (m.mean()) * abs(acc[m].mean() - conf[m].mean())
    return float(out)

def id_metrics(probs: np.ndarray, y: np.ndarray):
    pred = probs.argmax(axis=1)
    return {
        "acc": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "ece": ece(probs, y),
    }

def ood_metrics(scores_id: np.ndarray, scores_ood: np.ndarray):
    y = np.concatenate([np.zeros_like(scores_id), np.ones_like(scores_ood)])
    s = np.concatenate([scores_id, scores_ood])
    auroc = roc_auc_score(y, s)
    aupr = average_precision_score(y, s)
    ood_sorted = np.sort(scores_ood)
    idx = int(np.floor(0.05 * len(ood_sorted)))
    thr = ood_sorted[idx] if len(ood_sorted) else float("inf")
    fpr = float((scores_id >= thr).mean()) if len(scores_id) else 1.0
    return {"auroc": float(auroc), "aupr": float(aupr), "fpr95": fpr}
