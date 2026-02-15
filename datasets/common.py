from dataclasses import dataclass
import numpy as np

@dataclass
class HarDataset:
    X: np.ndarray        # [N,T,C]
    y: np.ndarray        # [N]
    subject: np.ndarray  # [N]
    label_names: list
    fs: int
