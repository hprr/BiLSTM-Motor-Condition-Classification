#!/usr/bin/env python3
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
import pandas as pd

# 加载已保存的规范数据
data = np.load('motor_fault_ds5_norm.npz')
X, y = data['X'], data['y']          # (3070, 2000, 8)

# 把每个通道当成一个变量 → 转成 (样本×时间步, 通道) 再算
N, T, C = X.shape
X_flat = X.reshape(-1, C)            # (3070*2000, 8)

# Spearman 相关矩阵
corr, pval = spearmanr(X_flat)       # 返回 (C, C)
corr_df = pd.DataFrame(corr,
        columns=[f'Ch{i}' for i in range(C)],
        index=[f'Ch{i}' for i in range(C)])

# 可视化
plt.figure(figsize=(6, 5))
sns.heatmap(corr_df, annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1)
plt.title('Spearman Correlation Matrix (8 Channels)')
plt.tight_layout()
plt.savefig('spearman_corr.png', dpi=300)
plt.show()

# 阈值
TH = 0.7
upper = np.triu(np.ones_like(corr), k=1).astype(bool)
high_pairs = np.argwhere(upper & (np.abs(corr) > TH))

# 删除策略：每对里去掉索引大的通道
to_remove = sorted(set(high_pairs[:, 1]))
retain = [i for i in range(C) if i not in to_remove]

print('High-correlation pairs (>0.7):', high_pairs.tolist())
print('Channels to remove:', to_remove)
print('Channels retained:', retain)


