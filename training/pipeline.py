import os
import json
import numpy as np

from datasets.loader import load_dataset
from training.train import train_trusttiny, infer_trusttiny
from evaluation.metrics import id_metrics, ood_metrics
from evaluation.ood import make_unseen_class_split, rotate_axes, inject_anomalies
from conformal.streaming_conformal import StreamingConformal
from evaluation.risk_coverage import selective_error_at_coverage
from privacy.run_privacy import run_privacy_suite

def _save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)

def run_loso_experiment(cfg, outdir, log):
    ds = load_dataset(cfg)
    X, y, subject = ds.X, ds.y, ds.subject
    label_names = ds.label_names
    num_classes = len(label_names)

    subj_ids = np.unique(subject)
    if cfg["protocol"].get("fast_dev_run", False):
        subj_ids = subj_ids[: int(cfg["protocol"].get("fast_subjects", 3))]
        m = np.isin(subject, subj_ids)
        X, y, subject = X[m], y[m], subject[m]

    results = []
    for test_subj in np.unique(subject):
        fold_dir = os.path.join(outdir, f"fold_subject_{int(test_subj)}")
        os.makedirs(fold_dir, exist_ok=True)

        train_mask = subject != test_subj
        test_mask = subject == test_subj
        Xtrain, ytrain = X[train_mask], y[train_mask]
        Xtest, ytest = X[test_mask], y[test_mask]

        ncal = max(1, int(round(len(Xtrain) * float(cfg["protocol"].get("calibration_frac", 0.1)))))
        Xcal, ycal = Xtrain[:ncal], ytrain[:ncal]
        Xtr, ytr   = Xtrain[ncal:], ytrain[ncal:]

        log.info(f"Fold subj={int(test_subj)} train={len(Xtr)} cal={len(Xcal)} test={len(Xtest)}")

        model_dir = os.path.join(fold_dir, "trusttiny")
        model, T = train_trusttiny(cfg, Xtr, ytr, Xcal, ycal, num_classes, model_dir, log)

        probs_id, trust_id, emb_id = infer_trusttiny(model, Xtest, T=T)
        idm = id_metrics(probs_id, ytest)

        ood_out = {}
        if cfg["ood"].get("unseen_class", True):
            unseen = int(np.unique(ytrain)[0])
            id_mask, ood_mask = make_unseen_class_split(ytest, unseen)
            if id_mask.any() and ood_mask.any():
                ood_out["unseen"] = ood_metrics(trust_id[id_mask], trust_id[ood_mask])

        if cfg["ood"].get("placement_shift", True):
            Xrot = rotate_axes(Xtest, max_deg=float(cfg["ood"].get("placement_rotation_deg", 25)))
            _, trust_rot, _ = infer_trusttiny(model, Xrot, T=T)
            ood_out["placement"] = ood_metrics(trust_id, trust_rot)

        if cfg["ood"].get("anomaly", True):
            Xan = inject_anomalies(
                Xtest,
                dropout_p=float(cfg["ood"].get("anomaly_dropout_p", 0.05)),
                saturation_p=float(cfg["ood"].get("anomaly_saturation_p", 0.03)),
                noise_std=float(cfg["ood"].get("anomaly_noise_std", 0.05)),
            )
            _, trust_an, _ = infer_trusttiny(model, Xan, T=T)
            ood_out["anomaly"] = ood_metrics(trust_id, trust_an)

        sel = {}
        if cfg["conformal"].get("enabled", True):
            conf = probs_id.max(axis=1)
            correct = (probs_id.argmax(axis=1) == ytest)
            conformal = StreamingConformal(
                target_coverage=float(cfg["conformal"].get("target_coverage", 0.90)),
                hysteresis_margin=float(cfg["conformal"].get("hysteresis_margin", 0.01)),
                bootstrap_min=int(cfg["conformal"].get("bootstrap_min", 64)),
            )
            accepted = []
            prev = False
            for i in range(len(conf)):
                ok, ap, as_, tau_p, tau_s = conformal.accept(conf[i], trust_id[i], prev_accepted=prev)
                accepted.append(ok)
                conformal.update(ap, as_)
                prev = ok
            accepted = np.asarray(accepted)
            achieved_cov = float(accepted.mean()) if len(accepted) else 0.0
            sel_err = float((~correct[accepted]).mean()) if accepted.any() else 1.0
            rank_err, rank_cov = selective_error_at_coverage(conf, correct, target=float(cfg["conformal"].get("target_coverage", 0.90)))
            sel = {"achieved_coverage": achieved_cov, "selective_error": sel_err, "rank_sel_err": rank_err, "rank_cov": rank_cov}

        fold_res = {"subject": int(test_subj), "id": idm, "ood": ood_out, "selective": sel}
        _save_json(os.path.join(fold_dir, "results.json"), fold_res)
        results.append(fold_res)

        if cfg["privacy"].get("enabled", True):
            priv_dir = os.path.join(fold_dir, "privacy")
            run_privacy_suite(cfg, emb_id, Xtest, ytest, outdir=priv_dir, log=log)

    # aggregate means
    def avg(path):
        vals=[]
        for r in results:
            o=r
            try:
                for k in path:
                    o=o[k]
                vals.append(float(o))
            except Exception:
                pass
        return float(np.mean(vals)) if vals else None

    summary = {
        "n_folds": len(results),
        "id_macro_f1_mean": avg(["id","macro_f1"]),
        "id_ece_mean": avg(["id","ece"]),
        "sel_err_mean": avg(["selective","selective_error"]),
        "sel_cov_mean": avg(["selective","achieved_coverage"]),
    }
    _save_json(os.path.join(outdir, "summary.json"), summary)
    log.info(f"Summary: {summary}")
