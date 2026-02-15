import numpy as np

def selective_error_at_coverage(conf: np.ndarray, correct: np.ndarray, target: float = 0.90):
    order = np.argsort(-conf)
    n = len(conf)
    k = int(np.ceil(target * n))
    k = max(1, min(n, k))
    corr = correct[order][:k].astype(np.float32)
    return float(1.0 - corr.mean()), float(k / n)
