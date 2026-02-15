import tensorflow as tf
from models.backbone_dwcnn import build_dwcnn_backbone
from models.backbone_tcn import build_tcn_backbone
from models.tiny_transformer import build_tiny_transformer_backbone
from models.heads import TrustHead, ConfidenceHead

def build_backbone(cfg, input_shape):
    b = cfg["model"]["backbone"]
    emb_dim = int(cfg["model"].get("embedding_dim", 64))
    width_mult = float(cfg["model"].get("width_mult", 1.0))
    use_se = bool(cfg["model"].get("use_se", True))

    if b == "dwcnn":
        return build_dwcnn_backbone(input_shape, embedding_dim=emb_dim, width_mult=width_mult, use_se=use_se)
    if b == "tcn":
        return build_tcn_backbone(input_shape, embedding_dim=emb_dim, width_mult=width_mult, use_se=use_se)
    if b == "tiny_transformer":
        return build_tiny_transformer_backbone(input_shape, embedding_dim=emb_dim, width_mult=width_mult)
    raise ValueError(f"Unknown backbone: {b}")

def build_trust_model(cfg, input_shape, num_classes):
    backbone = build_backbone(cfg, input_shape)
    head = TrustHead(num_classes=num_classes)
    x = tf.keras.Input(shape=input_shape, name="x")
    emb = backbone(x)
    logits, s = head(emb)
    return tf.keras.Model(x, {"logits": logits, "trust": s, "embedding": emb}, name="trusttiny_model")

def build_msp_model(cfg, input_shape, num_classes):
    backbone = build_backbone(cfg, input_shape)
    x = tf.keras.Input(shape=input_shape, name="x")
    emb = backbone(x)
    logits = tf.keras.layers.Dense(num_classes, name="logits")(emb)
    return tf.keras.Model(x, {"logits": logits, "embedding": emb}, name="msp_model")

def build_confidence_model(cfg, input_shape, num_classes):
    backbone = build_backbone(cfg, input_shape)
    x = tf.keras.Input(shape=input_shape, name="x")
    emb = backbone(x)
    logits = tf.keras.layers.Dense(num_classes, name="logits")(emb)
    conf = ConfidenceHead()(emb)
    return tf.keras.Model(x, {"logits": logits, "conf": conf, "embedding": emb}, name="confidence_model")
