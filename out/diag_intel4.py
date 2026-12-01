#!/usr/bin/env python3
"""Диагностика 4: где теряется уровень на НАСТОЯЩИХ провалах
original → damaged → tmax → выход v15, по полосам."""
import os
import sys

import numpy as np
import librosa
from scipy.ndimage import maximum_filter1d

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import restore as R

N_FFT, HOP, EPS = 704, 176, R.EPS


def main():
    y_d = librosa.load('damaged_voice.wav', sr=None, mono=True)[0]
    y_o = librosa.load('original_voice.mp3', sr=None, mono=True)[0]
    n = min(len(y_d), len(y_o))
    S_d = np.abs(librosa.stft(y_d[:n], n_fft=N_FFT, hop_length=HOP))
    S_o = np.abs(librosa.stft(y_o[:n], n_fft=N_FFT, hop_length=HOP))
    Db = 20 * np.log10(S_d + EPS)
    Ob = 20 * np.log10(S_o + EPS)

    notch, _ = R.detect_notches(Db, win=28, thr=18.0)
    tmax = maximum_filter1d(S_d, size=2 * 140 + 1, axis=1, mode='nearest')

    f0 = R.estimate_f0(y_d, 44100, HOP, N_FFT, fmin=75.0)
    hg = R.harmonic_gate(f0, S_d.shape[0], S_d.shape[1], 44100, N_FFT,
                         width_frac=0.25)
    w = R.band_weight(librosa.fft_frequencies(sr=44100, n_fft=N_FFT),
                      (150.0, 8000.0), 2.0)
    w = w * np.clip(1.0 - np.log2(np.maximum(
        librosa.fft_frequencies(sr=44100, n_fft=N_FFT), 1.0) / 8000.0)
        / 2.0, 0.0, 1.0)

    frame_db = 20 * np.log10(np.mean(S_d, axis=0) + EPS)
    sel = notch & (w[:, None] > 0)
    sel[:, frame_db < frame_db.max() + (-45.0)] = False

    # q-маска + потолок как в fill_temporal_max
    tmax_q = maximum_filter1d(S_d, size=2 * 64 + 1, axis=1, mode='nearest')
    quiet = frame_db < frame_db.max() + (-30.0)
    tmax2 = tmax.copy()
    tmax2[:, quiet] = tmax_q[:, quiet]
    fp90 = np.empty(S_d.shape[1])
    for t in range(S_d.shape[1]):
        m = ~sel[:, t]
        fp90[t] = (np.percentile(S_d[m, t], 90) if m.sum() >= 10
                   else np.percentile(S_d[:, t], 90))
    cap = fp90 * 10 ** (20.0 / 20.0)
    tmax3 = np.minimum(tmax2, cap[None, :])

    gain = np.maximum(1.0, tmax3 / (S_d + EPS))
    gs = 1.0 + w[:, None] * (gain - 1.0)
    gs = 1.0 + (gs - 1.0) * hg
    out = S_d.copy()
    out[sel] = (S_d * gs)[sel]

    fr = librosa.fft_frequencies(sr=44100, n_fft=N_FFT)
    strong = sel & (Ob > -25)          # настоящие провалы, original высокий
    print(f'{"полоса":>12} {"n":>7} {"orig":>7} {"dmg":>7} {"tmax":>7} '
          f'{"tmax/cap":>8} {"v15":>7} {"v15-orig":>8}')
    for lo, hi in [(150, 800), (800, 1600), (1600, 2700), (2700, 4300)]:
        m = (fr >= lo) & (fr < hi)[:, None] if False else None
        band = np.zeros(S_d.shape[0], dtype=bool)
        band[(fr >= lo) & (fr < hi)] = True
        s = strong & band[:, None]
        if s.sum() < 30:
            continue
        o = np.median(Ob[s])
        d = np.median(Db[s])
        tx = np.median(20 * np.log10(tmax[s] + EPS))
        tc = np.median(20 * np.log10(tmax3[s] + EPS))
        v = np.median(20 * np.log10(out[s] + EPS))
        print(f'{lo:5d}-{hi:<6d} {s.sum():7d} {o:7.1f} {d:7.1f} {tx:7.1f} '
              f'{tc:8.1f} {v:7.1f} {v - o:8.1f}')

    # вклад hg / cap / qmask: медиана v15 без того или иного
    for label, tt in [('tmax raw', tmax), ('+qmask', tmax2),
                      ('+cap', tmax3)]:
        g = np.maximum(1.0, tt / (S_d + EPS))
        o2 = 1.0 + w[:, None] * (g - 1.0)
        o2 = 1.0 + (o2 - 1.0) * hg
        out2 = S_d.copy()
        out2[sel] = (S_d * o2)[sel]
        band = np.zeros(S_d.shape[0], dtype=bool)
        band[(fr >= 2700) & (fr < 4300)] = True
        s = strong & band[:, None]
        print(f'HF 2700-4300 при {label:9s}: v15-orig = '
              f'{np.median(20 * np.log10(out2[s] + EPS) - Ob[s]):+.1f} дБ')

    # без hg
    g = np.maximum(1.0, tmax3 / (S_d + EPS))
    o2 = 1.0 + w[:, None] * (g - 1.0)
    out3 = S_d.copy()
    out3[sel] = (S_d * o2)[sel]
    band = np.zeros(S_d.shape[0], dtype=bool)
    band[(fr >= 2700) & (fr < 4300)] = True
    s = strong & band[:, None]
    print(f'HF 2700-4300 без hg:        v15-orig = '
          f'{np.median(20 * np.log10(out3[s] + EPS) - Ob[s]):+.1f} дБ')


if __name__ == '__main__':
    main()
