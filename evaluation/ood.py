import numpy as np

def rotate_axes(x: np.ndarray, max_deg: float = 25.0, rng=None):
    if rng is None:
        rng = np.random.default_rng(0)
    if x.shape[-1] not in (3, 6):
        return x
    deg = rng.uniform(-max_deg, max_deg)
    rad = np.deg2rad(deg)
    c, s = np.cos(rad), np.sin(rad)
    R = np.array([[c,-s,0],[s,c,0],[0,0,1]], dtype=np.float32)
    out = x.copy()
    out[...,0:3] = out[...,0:3] @ R.T
    if x.shape[-1] == 6:
        out[...,3:6] = out[...,3:6] @ R.T
    return out

def inject_anomalies(x: np.ndarray, dropout_p=0.05, saturation_p=0.03, noise_std=0.05, rng=None):
    if rng is None:
        rng = np.random.default_rng(0)
    out = x.copy()
    mask = rng.random(out.shape) < dropout_p
    out[mask] = 0.0
    sat = rng.random(out.shape) < saturation_p
    out[sat] = np.sign(out[sat]) * rng.uniform(2.0, 4.0, size=out[sat].shape)
    out = out + rng.normal(0.0, noise_std, size=out.shape).astype(np.float32)
    return out

def make_unseen_class_split(y: np.ndarray, unseen_class: int):
    id_mask = y != unseen_class
    ood_mask = y == unseen_class
    return id_mask, ood_mask
