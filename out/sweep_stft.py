#!/usr/bin/env python3
"""Разрешение STFT: n_fft/hop с сохранением физических масштабов окон."""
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

# эталонные масштабы: n_fft=1024, hop=256, win=41 бин, tmask=56 кадров
WIN_HZ = 41 * SR / 1024
TMASK_S = 56 * 256 / SR


def score(n_fft, hop, thr=20., harm_width=0.05, band=(150., 8000.), taper=2.0):
    S = librosa.stft(y, n_fft=n_fft, hop_length=hop, win_length=n_fft,
                     window='hann', center=True)
    mag = np.abs(S)
    phase = np.exp(1j * np.angle(S))
    db = 20 * np.log10(mag + R.EPS)
    win = max(5, int(round(WIN_HZ * n_fft / SR)))
    tm = max(2, int(round(TMASK_S * sr / hop)))
    notch = R.detect_notches(db, win=win, thr=thr)[0]
    f0 = R.estimate_f0(y, sr, hop, n_fft)
    hg = R.harmonic_gate(f0, mag.shape[0], mag.shape[1], sr, n_fft,
                         width_frac=harm_width)
    m2, _ = R.fill_temporal_max(mag, notch, tmask=tm, band=band,
                                band_taper_oct=taper, sr=sr,
                                harm_gate=hg)
    a = librosa.istft(m2 * phase, hop_length=hop, win_length=n_fft,
                      window='hann', center=True, length=len(y))
    a16 = librosa.resample(a, orig_sr=SR, target_sr=16000)
    n = min(len(a16), len(ref16))
    a16, r16 = a16[:n], ref16[:n]
    return (float(stoi(r16, a16, 16000, False)),
            float(stoi(r16, a16, 16000, True)), win, tm)


if __name__ == '__main__':
    t0 = time.time()
    rows = []
    for n_fft in (512, 768, 1024, 1536, 2048):
        hop = n_fft // 4
        for hw in (0.05, 0.10):
            s, e, win, tm = score(n_fft, hop, harm_width=hw)
            rows.append((s, e, n_fft, hop, hw, win, tm))
            print(f'n_fft {n_fft:4d} hop {hop:3d} hw {hw:4.2f} '
                  f'win {win:3d} tmask {tm:3d}  STOI {s:.4f} ESTOI {e:.4f}',
                  flush=True)
    print('\nТОП:')
    for s, e, n_fft, hop, hw, win, tm in sorted(rows, reverse=True):
        print(f'  STOI {s:.4f} ESTOI {e:.4f}  n_fft {n_fft} hop {hop} '
              f'hw {hw} win {win} tmask {tm}')
    print(f'\n{len(rows)} конфигураций за {time.time()-t0:.0f} с')
