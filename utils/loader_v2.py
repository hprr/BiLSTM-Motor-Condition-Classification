import pathlib

import scipy.io
import numpy as np
from typing import List, Tuple

class MultiMatLoader:
    def __init__(self, mat_paths: List[pathlib.Path], dec: int = 5):
        self.dec = dec
        self.data, self.labels = [], []
        for idx, p in enumerate(mat_paths):
            mat = scipy.io.loadmat(p, squeeze_me=True)
            # mat['train_data'] 形状 (N, 10000, 9)
            x = mat['train_data'][:, :self.dec*(mat['train_data'].shape[1]//self.dec), :8]
            x = x.reshape(x.shape[0], -1, self.dec, x.shape[-1]).mean(axis=2)  # (N, 2000, 8)
            self.data.append(x.astype(np.float32))
            self.labels.append(np.full(x.shape[0], idx, dtype=np.int32))
        self.X = np.concatenate(self.data, axis=0)   # (total, 2000, 8)
        self.y = np.concatenate(self.labels, axis=0) # (total,)
        self.class_names = [p.stem for p in mat_paths]

    def get_data(self):
        return self.X, self.y