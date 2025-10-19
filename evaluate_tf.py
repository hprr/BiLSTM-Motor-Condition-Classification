#!/usr/bin/env python3
# evaluate_tf.py
import os, sys, numpy as np, matplotlib.pyplot as plt, seaborn as sns
import tensorflow as tf
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve)
from sklearn.preprocessing import label_binarize
from utils.data_tf import load_dataset

os.chdir(os.path.dirname(os.path.abspath(__file__)))

# ---------------- 加载数据 & 模型 ----------------
X_train, y_train, X_val, y_val = load_dataset()
model = tf.keras.models.load_model('best_bilstm_tf.h5')

# ---------------- 预测 ----------------
y_pred_prob = model.predict(X_val, batch_size=64, verbose=0)
y_pred = y_pred_prob.argmax(axis=1)

# ---------------- 1. 分类报告 ----------------
print('\n>>> Classification Report <<<')
print(classification_report(y_val, y_pred, digits=4))

# ---------------- 2. 混淆矩阵 ----------------
cm = confusion_matrix(y_val, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['C0', 'C1', 'C2', 'C3', 'C4'],
            yticklabels=['C0', 'C1', 'C2', 'C3', 'C4'])
plt.title('Confusion Matrix (Validation)')
plt.ylabel('True'); plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.show()

# ---------------- 3. ROC-AUC (OvR) ----------------
# 二值化标签
y_val_bin = label_binarize(y_val, classes=[0, 1, 2, 3, 4])
n_classes = y_val_bin.shape[1]

# 计算每类 ROC
fpr, tpr, roc_auc = dict(), dict(), dict()
for i in range(n_classes):
    fpr[i], tpr[i], _ = roc_curve(y_val_bin[:, i], y_pred_prob[:, i])
    roc_auc[i] = roc_auc_score(y_val_bin[:, i], y_pred_prob[:, i])

# 微平均 ROC
fpr["micro"], tpr["micro"], _ = roc_curve(y_val_bin.ravel(), y_pred_prob.ravel())
roc_auc["micro"] = roc_auc_score(y_val_bin, y_pred_prob, average="micro")

# 绘图
plt.figure(figsize=(6, 5))
for i in range(n_classes):
    plt.plot(fpr[i], tpr[i], lw=2,
             label=f'C{i}  (AUC={roc_auc[i]:.3f})')
plt.plot(fpr["micro"], tpr["micro"],
         label=f'micro-average (AUC={roc_auc["micro"]:.3f})',
         color='navy', linestyle=':', lw=2)
plt.plot([0, 1], [0, 1], 'k--', lw=1)
plt.xlim([0.0, 1.0]); plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
plt.title('ROC Curve - Multi-class (OvR)')
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('roc_curve.png', dpi=300, bbox_inches='tight')
plt.show()

# ---------------- 4. 快速指标汇总 ----------------
acc = np.mean(y_pred == y_val)
print(f'\n>>> 汇总结果 <<<')
print(f'Accuracy : {acc:.4f}')
print(f'Micro-AUC: {roc_auc["micro"]:.4f}')