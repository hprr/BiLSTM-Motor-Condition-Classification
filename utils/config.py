
import pathlib
DATA_DIR   = pathlib.Path('../data')
MAT_FILES  = list(DATA_DIR.glob('*.mat'))
DECIMATE   = 5          # 5→1 下采样
SAMPLE_LEN = 10000 // DECIMATE   # 2000 点/样本
CHANNELS   = 8          # 前 8 维电气量