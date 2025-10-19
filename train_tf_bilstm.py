# train_tf_bilstm_viz.py
import os, sys, datetime
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import tensorflow as tf
from utils.data_tf import load_dataset, get_class_weight
from models.model_tf import build_bilstm
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, TensorBoard)
import matplotlib.pyplot as plt

# ---------------- 数据 ----------------
X_train, y_train, X_val, y_val = load_dataset()
class_weight = get_class_weight(y_train)

# ---------------- 模型 ----------------
model = build_bilstm()
model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])
model.summary()

# ---------------- 回调 ----------------
log_dir = os.path.join("logs", datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
tb = TensorBoard(log_dir=log_dir, histogram_freq=1)
callbacks = [
    EarlyStopping(patience=8, restore_best_weights=True),
    ModelCheckpoint('best_bilstm_tf.h5', save_best_only=True, verbose=1),
    ReduceLROnPlateau(factor=0.5, patience=4, verbose=1),
    tb
]

# ---------------- 训练 ----------------
print("\n>>> 开始训练 | 日志目录: logs/ <<<\n")
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=50,
    batch_size=64,
    class_weight=class_weight,
    callbacks=callbacks,
    verbose=2
)

# ---------------- 快速评估 ----------------
val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
print(f'\n[TF] Val Loss: {val_loss:.4f}  |  Val Accuracy: {val_acc:.4f}')

# ---------------- 保存历史曲线 PNG ----------------
plt.figure(figsize=(8, 3))
plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Train')
plt.plot(history.history['val_loss'], label='Val')
plt.title('Loss'); plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.legend(); plt.grid(alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(history.history['accuracy'], label='Train')
plt.plot(history.history['val_accuracy'], label='Val')
plt.title('Accuracy'); plt.xlabel('Epoch'); plt.ylabel('Accuracy'); plt.legend(); plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('training_curve.png', dpi=300, bbox_inches='tight')
print('训练曲线已保存 → training_curve.png')

# ---------------- 自动打开 TensorBoard ----------------
print('\n>>> 正在启动 TensorBoard ... <<<')
os.system(f'start chrome http://localhost:6006/ || start msedge http://localhost:6006/')
os.system(f'tensorboard --logdir={log_dir} --host=0.0.0.0 --port=6006')