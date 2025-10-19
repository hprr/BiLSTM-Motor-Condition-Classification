# build_dataset.py
import numpy as np
from config import MAT_FILES, DECIMATE
from loader_v2 import MultiMatLoader
from preprocess import normalize



loader = MultiMatLoader(MAT_FILES, dec=DECIMATE)
X_raw, y = loader.get_data()
X, scaler = normalize(X_raw)

np.savez('motor_fault_ds5_norm.npz', X=X, y=y, class_names=loader.class_names)
print('X shape:', X.shape, 'y shape:', y.shape)
print('Class distribution:', np.bincount(y))