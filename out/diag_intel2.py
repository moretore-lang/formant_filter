#!/usr/bin/env python3
"""Тонкая диагностика: зум спектрограммы + срезы спектра гласного."""
import os
import sys

import numpy as np
import librosa
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import restore as R

FILES = [('original', 'original_voice.mp3'),
         ('damaged', 'damaged_voice.wav'),
         ('v14', 'restored_voice_v14.wav'),
         ('v15', 'restored_voice_v15.wav')]


def load44(p):
    return librosa.load(p, sr=None, mono=True)[0]


def zoom_spec(t0=5.0, t1=8.0):
    sigs = [(n, load44(p)) for n, p in FILES]
    fig, axes = plt.subplots(len(sigs), 1, figsize=(15, 11), sharex=True)
    for ax, (name, y) in zip(axes, sigs):
        S = np.abs(librosa.stft(y, n_fft=4096, hop_length=512))
        D = librosa.amplitude_to_db(S, ref=np.max)
        times = librosa.times_like(D, sr=44100, hop_length=512)
        ax.imshow(D, origin='lower', aspect='auto', cmap='magma',
                  vmin=-70, vmax=0,
                  extent=[times[0], times[-1], 0, 22050])
        ax.set_ylim(0, 4500)
        ax.set_ylabel(name)
        ax.set_xlim(t0, t1)
    axes[-1].set_xlabel('time, s')
    fig.suptitle(f'zoom {t0}–{t1} s, 0–4.5 kHz, nfft 4096')
    fig.tight_layout()
    fig.savefig('out/intel_zoom2.png', dpi=110)
    plt.close(fig)
    print('[ok] out/intel_zoom2.png')


def slices(t=6.0, nfft=8192):
    """Спектральный срез на момент t: original vs damaged vs v15."""
    frame = int(t * 44100 / 512)
    fig, ax = plt.subplots(figsize=(13, 6))
    for name, path in FILES:
        y = load44(path)
        S = np.abs(librosa.stft(y, n_fft=nfft, hop_length=512))
        col = S[:, min(frame, S.shape[1] - 1)]
        fr = librosa.fft_frequencies(sr=44100, n_fft=nfft)
        m = fr <= 4500
        ax.plot(fr[m], 20 * np.log10(col[m] + 1e-9), label=name, alpha=0.8)
    ax.set_xlabel('Hz')
    ax.set_ylabel('dB')
    ax.set_title(f'spectral slice at t={t}s (nfft {nfft})')
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig('out/intel_slice.png', dpi=110)
    plt.close(fig)
    print('[ok] out/intel_slice.png')


if __name__ == '__main__':
    zoom_spec(5.0, 8.0)
    slices(6.0)
    slices(12.0)
