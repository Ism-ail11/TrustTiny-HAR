import tensorflow as tf

class TrustHead(tf.keras.Model):
    def __init__(self, num_classes: int, trust_hidden: int = 32, name="trust_head"):
        super().__init__(name=name)
        self.logits = tf.keras.layers.Dense(num_classes, name="logits")
        self.trust1 = tf.keras.layers.Dense(trust_hidden, activation="relu")
        self.trust2 = tf.keras.layers.Dense(1, activation="sigmoid")

    def call(self, emb, training=False):
        logits = self.logits(emb)
        s = self.trust2(self.trust1(emb))
        s = tf.squeeze(s, axis=-1)
        return logits, s

class ConfidenceHead(tf.keras.Model):
    def __init__(self, hidden: int = 32, name="confidence_head"):
        super().__init__(name=name)
        self.fc1 = tf.keras.layers.Dense(hidden, activation="relu")
        self.fc2 = tf.keras.layers.Dense(1, activation="sigmoid")

    def call(self, emb, training=False):
        c = self.fc2(self.fc1(emb))
        return tf.squeeze(c, axis=-1)
