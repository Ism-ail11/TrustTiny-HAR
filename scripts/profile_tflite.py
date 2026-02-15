import time
import numpy as np

def _require_tf():
    try:
        import tensorflow as tf
        return tf
    except Exception as e:
        raise ImportError("TensorFlow is required for TFLite profiling.") from e

def profile_tflite(tflite_path: str, n_runs: int = 100):
    tf = _require_tf()
    interpreter = tf.lite.Interpreter(model_path=tflite_path, num_threads=1)
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]
    shape = inp["shape"]
    if inp["dtype"] == np.int8:
        x = np.random.randint(-128, 127, size=shape, dtype=np.int8)
    else:
        x = np.random.normal(size=shape).astype(np.float32)
    for _ in range(10):
        interpreter.set_tensor(inp["index"], x)
        interpreter.invoke()
    t0 = time.perf_counter()
    for _ in range(n_runs):
        interpreter.set_tensor(inp["index"], x)
        interpreter.invoke()
        _ = interpreter.get_tensor(out["index"])
    t1 = time.perf_counter()
    return (t1 - t0) * 1000.0 / n_runs

def profile_tflite_cli(tflite_path: str):
    ms = profile_tflite(tflite_path)
    print(f"Avg latency: {ms:.3f} ms (interpreter, single-thread)")
