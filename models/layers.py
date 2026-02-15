import tensorflow as tf

class SqueezeExcite1D(tf.keras.layers.Layer):
    def __init__(self, channels: int, r: int = 8, **kwargs):
        super().__init__(**kwargs)
        hidden = max(4, channels // r)
        self.gap = tf.keras.layers.GlobalAveragePooling1D()
        self.fc1 = tf.keras.layers.Dense(hidden, activation="relu")
        self.fc2 = tf.keras.layers.Dense(channels, activation="hard_sigmoid")

    def call(self, x, training=False):
        s = self.gap(x)
        s = self.fc1(s)
        s = self.fc2(s)
        s = tf.expand_dims(s, axis=1)
        return x * s
