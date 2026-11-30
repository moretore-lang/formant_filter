#!/usr/bin/env python3
"""Тонкий перебор для n_fft 512/640/768 с физически масштабируемыми окнами."""
import os
import sys
import time

import numpy as np
import librosa

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import restore as R
from evaluate import load
from pystoi import stoi

SR = 44100
ref16 = load(os.path.join(ROOT, 'original_voice.mp3'))
y, sr = librosa.load(os.path.join(ROOT, 'damaged_voice.wav'), sr=None, mono=True)

# кэш STFT/F0 по (n_fft, hop)
CACHE = {}


def ctx(n_fft, hop):
    key = (n_fft, hop)
    if key not in CACHE:
        S = librosa.stft(y, n_fft=n_fft, hop_length=hop, win_length=n_fft,
                         window='hann', center=True)
        CACHE[key] = dict(mag=np.abs(S), phase=np.exp(1j * np.angle(S)),
                          f0=R.estimate_f0(y, sr, hop, n_fft, fmin=80.))
    return CACHE[key]


def score(n_fft, hop, thr=20., harm_width=0.05, band=(150., 8000.),
          taper=2.0, win_hz=1760., tmask_s=0.32, gate_db=-60.):
    d = ctx(n_fft, hop)
    mag, phase, f0 = d['mag'], d['phase'], d['f0']
    win = max(5, int(round(win_hz * n_fft / SR)))
    tm = max(2, int(round(tmask_s * SR / hop)))
    notch = R.detect_notches(20 * np.log10(mag + R.EPS), win=win, thr=thr)[0]
    hg = R.harmonic_gate(f0, mag.shape[0], mag.shape[1], sr, n_fft,
                         width_frac=harm_width)
    m2, _ = R.fill_temporal_max(mag, notch, tmask=tm, band=band,
                                band_taper_oct=taper, sr=sr, gate_db=gate_db,
                                harm_gate=hg)
    a = librosa.istft(m2 * phase, hop_length=hop, win_length=n_fft,
                      window='hann', center=True, length=len(y))
    a16 = librosa.resample(a, orig_sr=SR, target_sr=16000)
    n = min(len(a16), len(ref16))
    a16, r16 = a16[:n], ref16[:n]
    return (float(stoi(r16, a16, 16000, False)),
            float(stoi(r16, a16, 16000, True)))


if __name__ == '__main__':
    t0 = time.time()
    rows = []
    for n_fft in (512, 640, 768):
        hop = n_fft // 4
        for thr, hw, tms in ((16., 0.05, 0.32), (18., 0.05, 0.32),
                             (20., 0.05, 0.32), (22., 0.05, 0.32),
                             (18., 0.10, 0.32), (20., 0.10, 0.32),
                             (18., 0.05, 0.48), (20., 0.05, 0.48),
                             (18., 0.10, 0.48), (20., 0.10, 0.48)):
            s, e = score(n_fft, hop, thr=thr, harm_width=hw, tmask_s=tms)
            rows.append((s, e, n_fft, hop, thr, hw, tms))
            print(f'n_fft {n_fft:4d} thr {thr:4.0f} hw {hw:4.2f} '
                  f'tmask {tms:.2f}c  STOI {s:.4f} ESTOI {e:.4f}', flush=True)
    print('\nТОП-15:')
    for s, e, n_fft, hop, thr, hw, tms in sorted(rows, reverse=True)[:15]:
        print(f'  STOI {s:.4f} ESTOI {e:.4f}  n_fft {n_fft} hop {hop} '
              f'thr {thr:4.0f} hw {hw:4.2f} tmask {tms:.2f}c')
    print(f'\n{len(rows)} конфигураций за {time.time()-t0:.0f} с')
