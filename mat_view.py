#!/usr/bin/env python3
# mat_view_pretty.py
import pathlib
import scipy.io
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

FILES      = ['data/short_circuit_current_between_two_phases.mat',
              'data/short_circuit_current_in_phase_to_neutral.mat']
SAMPLE_IDX = 0
DEC        = 5
DPI        = 300
FIGSIZE    = (10, 6)          # 单图 2×2
CHANNELS   = [0, 4, 6, 7]     # U1, I2, Irot, Spd
LABELS     = ['Phase-1 Voltage (V)',
              'Phase-2 Current (A)',
              'Rotor Current (A)',
              'Rotor Speed (rpm)']

def load(mat_path):
    dat = scipy.io.loadmat(mat_path, squeeze_me=True)
    return dat['train_data']          # (N, 10000, 9)

def decimate(x, factor):
    pad = len(x) % factor
    if pad: x = x[:-pad]
    return x.reshape(-1, factor).mean(axis=1)

def plot_pretty(data, mat_name):
    sig = data[SAMPLE_IDX, :, :8]              # (10000, 8)
    t_ds = np.arange(sig.shape[0] // DEC) * DEC
    curves = [decimate(sig[:, ch], DEC) for ch in CHANNELS]

    sns.set_theme(style="whitegrid", font_scale=1.1)
    fig, axs = plt.subplots(2, 2, figsize=FIGSIZE, constrained_layout=True)
    for ax, y, lab in zip(axs.flat, curves, LABELS):
        ax.plot(t_ds, y, linewidth=1.4)
        ax.set_title(lab, fontsize=12)
        ax.set_xlabel('Time (down-sampled points)')
        ax.grid(True, alpha=0.4)
    fig.suptitle(f'{mat_name}  –  sample {SAMPLE_IDX}  –  decimate={DEC}', fontsize=13)
    out = pathlib.Path(mat_name).stem + f'_sample{SAMPLE_IDX}_pretty.png'
    fig.savefig(out, dpi=DPI, bbox_inches='tight')
    plt.close()
    print('saved →', out)

def main():
    for f in FILES:
        plot_pretty(load(f), f)

if __name__ == '__main__':
    main()