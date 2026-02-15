import os, json
import numpy as np

from privacy.sketch import make_projection, sketch
from privacy.reconstruction_attack import run_reconstruction
from privacy.membership_attack import run_membership_attack

def run_privacy_suite(cfg, emb_test, Xtest, ytest, outdir, log):
    os.makedirs(outdir, exist_ok=True)
    d = int(cfg["privacy"].get("sketch_dim", 32))
    sigma = float(cfg["privacy"].get("noise_sigma", 0.02))
    W = make_projection(emb_test.shape[1], d, seed=int(cfg.get("seed", 0)))
    z = sketch(emb_test, W, noise_sigma=sigma, seed=int(cfg.get("seed", 0)))

    rec = run_reconstruction(z[:min(len(z), 5000)], Xtest[:min(len(Xtest), 5000)], epochs=int(cfg["privacy"].get("attack_epochs", 3)))
    n = len(z)
    mem = run_membership_attack(z[:n//2], z[n//2:])

    out = {"sketch_dim": d, "noise_sigma": sigma, "reconstruction": rec, "membership": mem}
    with open(os.path.join(outdir, "privacy.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    log.info(f"Privacy saved: {os.path.join(outdir, 'privacy.json')}")
