import numpy as np
from sklearn.linear_model import LogisticRegression

def energy_from_logits(logits: np.ndarray) -> np.ndarray:
    m = logits.max(axis=1, keepdims=True)
    lse = m + np.log(np.exp(logits - m).sum(axis=1, keepdims=True))
    return (-lse.squeeze(1)).astype(np.float32)

def fit_phi_betas(E: np.ndarray, d: np.ndarray, is_ood: np.ndarray):
    zE = (E - E.mean()) / (E.std() + 1e-6)
    zD = (d - d.mean()) / (d.std() + 1e-6)
    X = np.stack([zE, zD], axis=1)
    clf = LogisticRegression(solver="lbfgs")
    clf.fit(X, is_ood.astype(int))
    beta_E, beta_d = clf.coef_.reshape(-1)
    bias = float(clf.intercept_[0])
    stats = {"muE": float(E.mean()), "sdE": float(E.std()+1e-6), "muD": float(d.mean()), "sdD": float(d.std()+1e-6)}
    return float(beta_E), float(beta_d), bias, stats

def phi(E: np.ndarray, d: np.ndarray, beta_E: float, beta_d: float, bias: float, stats: dict):
    zE = (E - stats["muE"]) / stats["sdE"]
    zD = (d - stats["muD"]) / stats["sdD"]
    z = beta_E * zE + beta_d * zD + bias
    return 1.0 / (1.0 + np.exp(-z))
