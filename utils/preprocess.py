# preprocess.py
from sklearn.preprocessing import StandardScaler

def normalize(X):
    """
    X: (N, T, C)  =>  reshape 成 (N*T, C) 做通道级 Z-score
    """
    N, T, C = X.shape
    X_reshaped = X.reshape(-1, C)          # (N*T, C)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_reshaped).reshape(N, T, C)
    return X_scaled, scaler   # scaler 留给测试集复用