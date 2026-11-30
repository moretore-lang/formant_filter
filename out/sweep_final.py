#!/usr/bin/env python3
"""Финальная доводка: n_fft 576/640/704, win_hz, fmin, tmask."""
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
CACHE = {}


def ctx(n_fft, hop, fmin):
    key = (n_fft, hop, fmin)
    if key not in CACHE:
        S = librosa.stft(y, n_fft=n_fft, hop_length=hop, win_length=n_fft,
                         window='hann', center=True)
        CACHE[key] = dict(mag=np.abs(S), phase=np.exp(1j * np.angle(S)),
                          f0=R.estimate_f0(y, sr, hop, n_fft, fmin=fmin))
    return CACHE[key]


def score(n_fft, hop, thr=18., harm_width=0.075, band=(150., 8000.),
          taper=2.0, win_hz=1760., tmask_s=0.40, gate_db=-60., fmin=60.):
    d = ctx(n_fft, hop, fmin)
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
    for n_fft in (576, 640, 704):
        hop = n_fft // 4
        for win_hz, thr, hw, tms in (
                (1200., 18., 0.075, 0.40),
                (1760., 18., 0.075, 0.40),
                (2500., 18., 0.075, 0.40),
                (3500., 18., 0.075, 0.40),
                (1760., 16., 0.075, 0.40),
                (1760., 20., 0.075, 0.40),
                (1760., 18., 0.05, 0.40),
                (1760., 18., 0.10, 0.40),
                (1760., 18., 0.075, 0.32),
                (1760., 18., 0.075, 0.56)):
            s, e = score(n_fft, hop, thr=thr, harm_width=hw,
                         win_hz=win_hz, tmask_s=tms, fmin=60.)
            rows.append((s, e, n_fft, hop, win_hz, thr, hw, tms))
            print(f'n_fft {n_fft:4d} win {win_hz:4.0f}Гц thr {thr:4.0f} '
                  f'hw {hw:5.3f} tmask {tms:.2f}c STOI {s:.4f} ESTOI {e:.4f}',
                  flush=True)
    print('\nТОП-15:')
    for s, e, n_fft, hop, wh, thr, hw, tms in sorted(rows, reverse=True)[:15]:
        print(f'  STOI {s:.4f} ESTOI {e:.4f}  n_fft {n_fft} hop {hop} '
              f'win {wh:.0f}Гц thr {thr:.0f} hw {hw:.3f} tmask {tms:.2f}c')
    print(f'\n{len(rows)} конфигураций за {time.time()-t0:.0f} с')
