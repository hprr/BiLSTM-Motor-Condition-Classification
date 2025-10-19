#!/usr/bin/env python3
# split_dataset.py
import numpy as np
from sklearn.model_selection import train_test_split

data = np.load('motor_fault_ds5_norm.npz')
X, y = data['X'], data['y']          # (3070, 2000, 8)

# 1. 去重：把每条样本压平成向量，再用 unique 返回索引
X_flat = X.reshape(X.shape[0], -1)
_, unique_idx = np.unique(X_flat, axis=0, return_index=True)
X, y = X[unique_idx], y[unique_idx]
print('After dedup:', X.shape, np.bincount(y))

# 2. 再分层划分
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)

# 保存
np.savez('../data/train.npz', X=X_train, y=y_train)
np.savez('../data/val.npz',   X=X_val,   y=y_val)


# 标签对照表
class_names = data.get('class_names', ['no_fail', 'rotor_exc', 'two_phase', 'ph_neutral', 'rotor_curr'])
label_info = {str(i): name for i, name in enumerate(class_names)}  # ← key 转字符串
np.savez('../data/label_info.npz', **label_info)

# 构建结果
print('>>> 构建结果 <<<')
print('X_train shape:', X_train.shape)
print('X_val   shape:', X_val.shape)
print('Train class dist:', np.bincount(y_train))
print('Val   class dist:', np.bincount(y_val))