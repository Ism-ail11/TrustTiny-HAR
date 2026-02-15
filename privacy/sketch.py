import numpy as np

def make_projection(in_dim: int, out_dim: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(in_dim, out_dim)).astype(np.float32)
    Q, _ = np.linalg.qr(A)
    return Q.astype(np.float32)

def sketch(emb: np.ndarray, W: np.ndarray, noise_sigma: float = 0.0, seed: int = 0):
    z = emb @ W
    if noise_sigma and noise_sigma > 0:
        rng = np.random.default_rng(seed)
        z = z + rng.normal(0.0, noise_sigma, size=z.shape).astype(np.float32)
    return z.astype(np.float32)
