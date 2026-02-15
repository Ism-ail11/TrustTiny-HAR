import numpy as np
import tensorflow as tf

def build_decoder(sketch_dim: int, T: int, C: int):
    inp = tf.keras.Input(shape=(sketch_dim,))
    x = tf.keras.layers.Dense(128, activation="relu")(inp)
    x = tf.keras.layers.Dense(T*C)(x)
    out = tf.keras.layers.Reshape((T, C))(x)
    return tf.keras.Model(inp, out, name="decoder")

def nrmse(x, xhat, eps=1e-8):
    num = np.linalg.norm(x - xhat)
    den = np.linalg.norm(x) + eps
    return float(num / den)

def channel_corr(x, xhat):
    C = x.shape[-1]
    cs=[]
    for c in range(C):
        a = x[...,c].reshape(-1)
        b = xhat[...,c].reshape(-1)
        if a.std() < 1e-6 or b.std() < 1e-6:
            cs.append(0.0)
        else:
            cs.append(float(np.corrcoef(a,b)[0,1]))
    return float(np.mean(cs))

def run_reconstruction(sketches: np.ndarray, X: np.ndarray, epochs: int = 3, batch_size: int = 256):
    T, C = X.shape[1], X.shape[2]
    dec = build_decoder(sketches.shape[1], T, C)
    dec.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")
    dec.fit(sketches, X, epochs=epochs, batch_size=batch_size, verbose=0)
    Xhat = dec.predict(sketches, batch_size=batch_size, verbose=0)
    return {"nrmse": nrmse(X, Xhat), "corr": channel_corr(X, Xhat)}
