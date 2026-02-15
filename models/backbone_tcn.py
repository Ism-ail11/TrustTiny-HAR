import tensorflow as tf
from models.layers import SqueezeExcite1D

def _tcn_block(x, out_ch, dilation, use_se=True, r=8, name=None):
    in_ch = int(x.shape[-1])
    y = tf.keras.layers.Conv1D(in_ch, 3, padding="causal", dilation_rate=dilation, use_bias=False, groups=in_ch)(x)
    y = tf.keras.layers.Conv1D(out_ch, 1, padding="same", use_bias=False)(y)
    y = tf.keras.layers.BatchNormalization()(y)
    if use_se:
        y = SqueezeExcite1D(out_ch, r=r)(y)
    y = tf.keras.layers.ReLU()(y)
    if in_ch != out_ch:
        x = tf.keras.layers.Conv1D(out_ch, 1, padding="same", use_bias=False)(x)
    return tf.keras.layers.Add(name=name)([x, y])

def build_tcn_backbone(input_shape, embedding_dim=64, width_mult=1.0, use_se=True, name="tcn_backbone"):
    def ch(x): return int(round(x * width_mult))
    inp = tf.keras.Input(shape=input_shape, name="x")
    x = tf.keras.layers.Conv1D(ch(32), 3, padding="same", use_bias=False)(inp)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)

    dilations = [1,2,4,8]
    channels = [ch(32), ch(48), ch(64), ch(64)]
    for i,(d,c) in enumerate(zip(dilations, channels)):
        x = _tcn_block(x, c, dilation=d, use_se=use_se, name=f"tcn_{i}")

    x = tf.keras.layers.GlobalAveragePooling1D()(x)
    emb = tf.keras.layers.Dense(embedding_dim, name="embedding")(x)
    return tf.keras.Model(inp, emb, name=name)
