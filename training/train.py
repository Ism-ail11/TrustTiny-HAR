import os
import numpy as np
import tensorflow as tf

from models.factory import build_trust_model, build_msp_model
from training.calibration import temperature_scale
from training.prototypes import fit_mahalanobis, mahalanobis_min
from training.distillation import energy_from_logits, fit_phi_betas, phi as phi_fn
from training.outlier_exposure import make_oe_batch

def _softmax(logits):
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

def train_trusttiny(cfg, Xtr, ytr, Xcal, ycal, num_classes, outdir, log):
    os.makedirs(outdir, exist_ok=True)
    input_shape = Xtr.shape[1:]
    model = build_trust_model(cfg, input_shape, num_classes)

    # Teacher: pragmatic single-model teacher
    teacher = build_msp_model(cfg, input_shape, num_classes)
    teacher.compile(
        optimizer=tf.keras.optimizers.Adam(float(cfg["training"]["lr"])),
        loss={"logits": tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)},
    )
    epochs = int(cfg["protocol"].get("fast_epochs", 2)) if cfg["protocol"].get("fast_dev_run", False) else int(cfg["training"]["epochs"])
    teacher.fit(Xtr, {"logits": ytr}, epochs=epochs, batch_size=int(cfg["training"]["batch_size"]), verbose=0)

    # Teacher signals on calibration
    t_out = teacher.predict(Xcal, batch_size=256, verbose=0)
    t_logits = t_out["logits"]
    t_emb = t_out["embedding"]
    E = energy_from_logits(t_logits)
    mu, inv = fit_mahalanobis(t_emb, ycal, num_classes)
    dM = mahalanobis_min(t_emb, mu, inv)

    # OOD proxy: corrupted calibration windows
    Xood = make_oe_batch(Xcal[:min(len(Xcal), 512)], cfg)
    ood_out = teacher.predict(Xood, batch_size=256, verbose=0)
    E_ood = energy_from_logits(ood_out["logits"])
    dM_ood = mahalanobis_min(ood_out["embedding"], mu, inv)

    beta_E, beta_d, bias, stats = fit_phi_betas(
        np.concatenate([E, E_ood]),
        np.concatenate([dM, dM_ood]),
        np.concatenate([np.zeros_like(E), np.ones_like(E_ood)]),
    )

    # Distillation targets on train set
    t_tr = teacher.predict(Xtr, batch_size=256, verbose=0)
    t_probs_tr = _softmax(t_tr["logits"]).astype(np.float32)
    E_tr = energy_from_logits(t_tr["logits"])
    dM_tr = mahalanobis_min(t_tr["embedding"], mu, inv)
    phi_tr = phi_fn(E_tr, dM_tr, beta_E, beta_d, bias, stats).astype(np.float32)

    kd_w = float(cfg["trust"].get("kd_weight", 0.5))
    s_w  = float(cfg["trust"].get("s_weight", 0.5))

    ce = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    kl = tf.keras.losses.KLDivergence()
    opt = tf.keras.optimizers.Adam(float(cfg["training"]["lr"]))

    ds = tf.data.Dataset.from_tensor_slices((Xtr, ytr, t_probs_tr, phi_tr))
    ds = ds.shuffle(min(5000, len(Xtr))).batch(int(cfg["training"]["batch_size"])).prefetch(tf.data.AUTOTUNE)

    steps_per_epoch = int(cfg["protocol"].get("fast_steps_per_epoch", 50)) if cfg["protocol"].get("fast_dev_run", False) else None
    for ep in range(epochs):
        losses = []
        it = iter(ds)
        nsteps = steps_per_epoch if steps_per_epoch is not None else len(Xtr) // int(cfg["training"]["batch_size"]) + 1
        for _ in range(nsteps):
            try:
                xb, yb, pb_t, phi_b = next(it)
            except StopIteration:
                break
            with tf.GradientTape() as tape:
                out = model(xb, training=True)
                logits = out["logits"]
                s = out["trust"]
                p_s = tf.nn.softmax(logits, axis=-1)
                loss = ce(yb, logits) + kd_w * kl(pb_t, p_s) + s_w * tf.reduce_mean(tf.abs(s - phi_b))
            grads = tape.gradient(loss, model.trainable_variables)
            opt.apply_gradients(zip(grads, model.trainable_variables))
            losses.append(float(loss.numpy()))
        log.info(f"epoch {ep+1}/{epochs} loss={np.mean(losses):.4f}")

    T = 1.0
    if bool(cfg["model"].get("temperature_scaling", True)):
        logits_cal = model.predict(Xcal, batch_size=256, verbose=0)["logits"]
        T = temperature_scale(logits_cal, ycal)
        log.info(f"Temperature T={T:.3f}")

    model.save(os.path.join(outdir, "keras_model"))
    np.savez(os.path.join(outdir, "calib_artifacts.npz"),
             T=T, mu=mu, inv=inv, beta_E=beta_E, beta_d=beta_d, bias=bias, **stats)
    return model, T

def infer_trusttiny(model, X, T=1.0):
    out = model.predict(X, batch_size=256, verbose=0)
    logits = out["logits"] / float(T)
    probs = tf.nn.softmax(logits, axis=-1).numpy()
    trust = out["trust"].astype(np.float32)
    emb = out["embedding"].astype(np.float32)
    return probs, trust, emb
