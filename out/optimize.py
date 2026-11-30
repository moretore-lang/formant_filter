#!/usr/bin/env python3
"""Поиск лучших параметров восстановления без перезаписи wav на каждом шаге."""
import os
import sys
import time

import numpy as np
import librosa

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import restore as R
from evaluate import load, metrics
from pystoi import stoi

SR = 44100
N_FFT = 1024
HOP = 256

ref16 = load(os.path.join(ROOT, 'original_voice.mp3'))
y, sr = librosa.load(os.path.join(ROOT, 'damaged_voice.wav'), sr=None, mono=True)
S = librosa.stft(y, n_fft=N_FFT, hop_length=HOP, win_length=N_FFT,
                 window='hann', center=True)
mag = np.abs(S)
phase = np.exp(1j * np.angle(S))
mag_db = 20 * np.log10(mag + R.EPS)
f0 = R.estimate_f0(y, sr, HOP, N_FFT)
nb, nt = mag.shape

cache = {}


def score(thr=20.0, tmask=24, win=31, harm_width=0.25,
          band=(150., 8000.), taper=1.0, gate_db=-60.0, method='tmax_harm'):
    key = (thr, win)
    if key not in cache:
        cache[key] = R.detect_notches(mag_db, win=win, thr=thr)[0]
    notch = cache[key]

    hg = None
    if method == 'tmax_harm':
        hg = R.harmonic_gate(f0, nb, nt, sr, N_FFT, width_frac=harm_width)

    m2, stats = R.fill_temporal_max(
        mag, notch, tmask=tmask, band=band, band_taper_oct=taper,
        sr=sr, gate_db=gate_db, harm_gate=hg)

    a = librosa.istft(m2 * phase, hop_length=HOP, win_length=N_FFT,
                      window='hann', center=True, length=len(y))
    a16 = librosa.resample(a, orig_sr=SR, target_sr=16000)
    n = min(len(a16), len(ref16))
    a16, r16 = a16[:n], ref16[:n]
    s = stoi(r16, a16, 16000, extended=False)
    e = stoi(r16, a16, 16000, extended=True)
    return float(s), float(e), stats


if __name__ == '__main__':
    t0 = time.time()
    print('warmup:', score())
    print(f'{time.time()-t0:.1f} s')
