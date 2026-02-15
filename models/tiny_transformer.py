import tensorflow as tf

def build_tiny_transformer_backbone(input_shape, embedding_dim=64, width_mult=1.0, name="tiny_transformer"):
    d_model = int(round(64 * width_mult))
    num_heads = 2
    ff = int(round(128 * width_mult))

    inp = tf.keras.Input(shape=input_shape, name="x")
    x = tf.keras.layers.Dense(d_model)(inp)

    attn = tf.keras.layers.MultiHeadAttention(num_heads=num_heads, key_dim=d_model // num_heads, dropout=0.0)
    y = attn(x, x)
    x = tf.keras.layers.LayerNormalization()(x + y)

    y = tf.keras.layers.Dense(ff, activation="relu")(x)
    y = tf.keras.layers.Dense(d_model)(y)
    x = tf.keras.layers.LayerNormalization()(x + y)

    x = tf.keras.layers.GlobalAveragePooling1D()(x)
    emb = tf.keras.layers.Dense(embedding_dim, name="embedding")(x)
    return tf.keras.Model(inp, emb, name=name)
