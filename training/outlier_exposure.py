import numpy as np
from evaluation.ood import inject_anomalies

def make_oe_batch(x: np.ndarray, cfg, rng=None):
    if rng is None:
        rng = np.random.default_rng(0)
    return inject_anomalies(
        x,
        dropout_p=float(cfg["ood"].get("anomaly_dropout_p", 0.05)),
        saturation_p=float(cfg["ood"].get("anomaly_saturation_p", 0.03)),
        noise_std=float(cfg["ood"].get("anomaly_noise_std", 0.05)),
        rng=rng,
    )
