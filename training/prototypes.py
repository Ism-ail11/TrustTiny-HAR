import numpy as np

def fit_mahalanobis(emb: np.ndarray, y: np.ndarray, num_classes: int, reg: float = 1e-3):
    mu = np.stack([emb[y == k].mean(axis=0) for k in range(num_classes)], axis=0).astype(np.float32)
    Xc = emb - emb.mean(axis=0, keepdims=True)
    cov = (Xc.T @ Xc) / max(1, (len(emb)-1))
    cov = cov + reg * np.eye(cov.shape[0], dtype=np.float32)
    inv = np.linalg.inv(cov).astype(np.float32)
    return mu, inv

def mahalanobis_min(emb: np.ndarray, mu: np.ndarray, inv_cov: np.ndarray):
    diff = emb[:,None,:] - mu[None,:,:]
    d = np.einsum("bkd,dd,bkd->bk", diff, inv_cov, diff)
    return d.min(axis=1).astype(np.float32)
