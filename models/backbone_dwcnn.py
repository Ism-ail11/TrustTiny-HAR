import tensorflow as tf
from models.layers import SqueezeExcite1D

def build_dwcnn_backbone(input_shape, embedding_dim=64, width_mult=1.0, use_se=True, name="dwcnn_backbone"):
    def ch(x): return int(round(x * width_mult))

    inp = tf.keras.Input(shape=input_shape, name="x")
    x = tf.keras.layers.Conv1D(ch(32), 5, padding="same", use_bias=False)(inp)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)

    x = tf.keras.layers.Conv1D(ch(32), 5, strides=2, padding="same", use_bias=False, groups=ch(32))(x)
    x = tf.keras.layers.Conv1D(ch(48), 1, padding="same", use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    if use_se:
        x = SqueezeExcite1D(ch(48), r=8)(x)
    x = tf.keras.layers.ReLU()(x)

    x = tf.keras.layers.Conv1D(ch(48), 5, strides=2, padding="same", use_bias=False, groups=ch(48))(x)
    x = tf.keras.layers.Conv1D(ch(64), 1, padding="same", use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    if use_se:
        x = SqueezeExcite1D(ch(64), r=8)(x)
    x = tf.keras.layers.ReLU()(x)

    x = tf.keras.layers.Conv1D(ch(64), 3, dilation_rate=2, padding="same", use_bias=False, groups=ch(64))(x)
    x = tf.keras.layers.Conv1D(ch(72), 1, padding="same", use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)

    x = tf.keras.layers.GlobalAveragePooling1D()(x)
    emb = tf.keras.layers.Dense(embedding_dim, name="embedding")(x)
    return tf.keras.Model(inp, emb, name=name)
