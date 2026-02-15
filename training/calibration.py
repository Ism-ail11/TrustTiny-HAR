import numpy as np
import tensorflow as tf

def temperature_scale(logits: np.ndarray, y: np.ndarray, max_iter: int = 200, lr: float = 0.05):
    t = tf.Variable(1.0, dtype=tf.float32)
    y_tf = tf.constant(y, dtype=tf.int32)
    logits_tf = tf.constant(logits, dtype=tf.float32)
    opt = tf.keras.optimizers.Adam(lr)
    for _ in range(max_iter):
        with tf.GradientTape() as tape:
            scaled = logits_tf / t
            loss = tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(labels=y_tf, logits=scaled))
        g = tape.gradient(loss, [t])
        opt.apply_gradients(zip(g, [t]))
        t.assign(tf.clip_by_value(t, 1e-3, 100.0))
    return float(t.numpy())
