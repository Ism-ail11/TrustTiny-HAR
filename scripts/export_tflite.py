import os
import numpy as np

def _require_tf():
    try:
        import tensorflow as tf
        return tf
    except Exception as e:
        raise ImportError("TensorFlow is required to export TFLite.") from e

def representative_dataset_gen(X, n=256):
    for i in range(min(n, len(X))):
        yield [X[i:i+1].astype(np.float32)]

def export_tflite(keras_model_dir: str, X_rep: np.ndarray, out_path: str, int8: bool = True):
    tf = _require_tf()
    converter = tf.lite.TFLiteConverter.from_saved_model(keras_model_dir)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    if int8:
        converter.representative_dataset = lambda: representative_dataset_gen(X_rep, n=min(256, len(X_rep)))
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8
    tflite_model = converter.convert()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(tflite_model)
    return out_path

def tflite_to_c_array(tflite_path: str, header_path: str, var_name: str = "g_model"):
    data = open(tflite_path, "rb").read()
    arr = ", ".join(str(b) for b in data)
    lines = []
    lines.append("#ifndef TRUSTTINY_MODEL_H_")
    lines.append("#define TRUSTTINY_MODEL_H_")
    lines.append("#include <cstdint>")
    lines.append(f"alignas(16) const unsigned char {var_name}[] = {{ {arr} }};")
    lines.append(f"const unsigned int {var_name}_len = {len(data)};")
    lines.append("#endif")
    os.makedirs(os.path.dirname(header_path), exist_ok=True)
    with open(header_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return header_path

def export_tflite_cli(cfg, model_dir: str, outdir):
    from datasets.loader import load_dataset
    ds = load_dataset(cfg)
    X = ds.X
    if outdir is None:
        outdir = cfg["tflite"].get("export_dir", "outputs/tflite")
    os.makedirs(outdir, exist_ok=True)
    tflite_path = os.path.join(outdir, "trusttiny_int8.tflite" if cfg["tflite"].get("int8", True) else "trusttiny_fp32.tflite")
    export_tflite(os.path.join(model_dir, "keras_model"), X_rep=X[: int(cfg["tflite"].get("representative_samples", 256))], out_path=tflite_path, int8=bool(cfg["tflite"].get("int8", True)))
    header_path = os.path.join(outdir, "trusttiny_model.h")
    tflite_to_c_array(tflite_path, header_path)
    print("Wrote:", tflite_path)
    print("Wrote:", header_path)
