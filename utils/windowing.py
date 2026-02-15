import numpy as np

def sliding_windows(x: np.ndarray, y: np.ndarray, win: int, step: int):
    xs, ys = [], []
    for start in range(0, len(x) - win + 1, step):
        end = start + win
        xs.append(x[start:end])
        seg = y[start:end]
        vals, counts = np.unique(seg, return_counts=True)
        ys.append(vals[counts.argmax()])
    return np.stack(xs, axis=0), np.asarray(ys)
