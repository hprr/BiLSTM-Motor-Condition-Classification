# data_tf.py
import numpy as np
import tensorflow as tf

def load_dataset():
    train = np.load('data/train.npz')
    val   = np.load('data/val.npz')
    common = np.intersect1d(train, val)
    print('Common label ids:', len(common), '（应为 0）')
    X_train, y_train = train['X'], train['y']
    X_val,   y_val   = val['X'], val['y']
    return X_train, y_train, X_val, y_val

def get_class_weight(y):
    from sklearn.utils import class_weight
    classes = np.unique(y)
    weight  = class_weight.compute_class_weight('balanced', classes=classes, y=y)
    return dict(enumerate(weight))

# X_train, y_train , X_val, y_yal = load_dataset()