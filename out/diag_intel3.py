#!/usr/bin/env python3
"""Диагностика 3: потолок tmax по полосам + LPC-огибающая кадра."""
import os
import sys

import numpy as np
import librosa
from scipy.ndimage import maximum_filter1d
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import restore as R

N_FFT, HOP = 704, 176
EPS = R.EPS


def load44(p):
    return librosa.load(p, sr=None, mono=True)[0]


def ceiling():
    """Насколько tmax (damaged) ниже original на НАСТОЯЩИХ провалах."""
    y_d = load44('damaged_voice.wav')
    y_o = load44('original_voice.mp3')
    n = min(len(y_d), len(y_o))
    S_d = np.abs(librosa.stft(y_d[:n], n_fft=N_FFT, hop_length=HOP))
    S_o = np.abs(librosa.stft(y_o[:n], n_fft=N_FFT, hop_length=HOP))
    Db, Ob = 20 * np.log10(S_d + EPS), 20 * np.log10(S_o + EPS)
    notch, _ = R.detect_notches(Db, win=28, thr=18.0)
    tmax = maximum_filter1d(S_d, size=2 * 140 + 1, axis=1, mode='nearest')
    Tmax = 20 * np.log10(tmax + EPS)
    fr = librosa.fft_frequencies(sr=44100, n_fft=N_FFT)

    print(f'{"полоса":>12} {"notch %":>8} {"orig":>7} {"tmax":>7} '
          f'{"потолок, дБ":>11}')
    for lo, hi in [(150, 800), (800, 1600), (1600, 2700), (2700, 4300)]:
        m = (fr >= lo) & (fr < hi)
        sel = np.zeros_like(notch)
        sel[m] = True
        sel &= notch
        # только «настоящие» провалы: original там был высоким
        strong = sel & (Ob > -25)
        if strong.sum() < 50:
            continue
        gap = np.median(Ob[strong] - Tmax[strong])
        print(f'{lo:5d}-{hi:<5d} {sel.mean() / max(notch.mean(), 1e-9) * 100:7.1f}% '
              f'{np.median(Ob[strong]):7.1f} {np.median(Tmax[strong]):7.1f} '
              f'{gap:11.1f}')


def lpc_slice(t=12.0, order=20):
    """Срез спектра + LPC-огибающая от damaged-кадра."""
    y_d = load44('damaged_voice.wav')
    y_o = load44('original_voice.mp3')
    y_v = load44('restored_voice_v15.wav')
    n = min(len(y_d), len(y_o))
    c = int(t * 44100)
    wlen = int(0.040 * 44100)  # 40 мс
    a0 = c - wlen // 2
    seg_d = y_d[a0:a0 + wlen]
    seg_o = y_o[a0:a0 + wlen]
    win = np.hamming(wlen)

    # LPC по damaged (окно Хамминга)
    a = np.asarray(librosa.lpc(seg_d * win, order=order))
    w = np.linspace(0, np.pi, 4096)
    # |H(w)| = 1/|A(e^jw)|
    A = np.polyval(a, np.exp(-1j * w))
    env_db = 20 * np.log10(1.0 / (np.abs(A) + EPS))
    freqs = w / np.pi * 22050

    # спектральные срезы (nfft 8192, то же окно 40 мс)
    def seg_from(y):
        b = c - wlen // 2
        return y[b:b + wlen]

    def slice_db(y):
        S = np.abs(np.fft.rfft(seg_from(y) * win, 8192))
        return 20 * np.log10(S + EPS), np.fft.rfftfreq(8192, 1 / 44100)

    d_db, d_fr = slice_db(y_d)
    o_db, o_fr = slice_db(y_o)
    v_db, v_fr = slice_db(y_v)

    fig, ax = plt.subplots(figsize=(13, 6))
    m = d_fr <= 4500
    ax.plot(d_fr[m], o_db[m], label='original', color='blue', alpha=0.7)
    ax.plot(d_fr[m], d_db[m], label='damaged', color='orange', alpha=0.7)
    ax.plot(d_fr[m], v_db[m], label='v15', color='red', alpha=0.7)
    me = freqs <= 4500
    # LPC-границу нужно выровнить по уровню (медиана damaged)
    shift = np.median(d_db[m]) - np.median(env_db[me])
    ax.plot(freqs[me], env_db[me] + shift, label=f'LPC{order} от damaged',
            color='green', lw=2, ls='--')
    ax.set_xlabel('Hz')
    ax.set_ylabel('dB')
    ax.set_title(f't={t}s: срез + LPC-огибающая')
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig('out/intel_lpc.png', dpi=110)
    plt.close(fig)
    print('[ok] out/intel_lpc.png')


if __name__ == '__main__':
    print('== потолок tmax на настоящих провалах ==')
    ceiling()
    print('== LPC ==')
    lpc_slice(12.0)
    lpc_slice(6.0)
