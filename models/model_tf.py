# model_tf.py
import tensorflow as tf
from tensorflow.keras import layers

def build_bilstm(input_len=2000, input_dim=8, num_classes=5):
    model = tf.keras.Sequential([
        layers.Input(shape=(input_len, input_dim)),
        layers.Bidirectional(layers.LSTM(128, return_sequences=True)),
        layers.Bidirectional(layers.LSTM(64)),
        layers.Dropout(0.3),
        layers.Dense(32, activation='relu'),
        layers.Dense(num_classes, activation='softmax')
    ])
    return model