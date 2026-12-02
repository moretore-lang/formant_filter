#!/usr/bin/env python3
"""Исследование: сколько доминирующих гармоник можно вырезать из
оригинала и восстановить до «понятного» результата.

Для каждого N из SWEEP:
  - из оригинала вырезаются N сильнейших пиков речевого кадра
    (±1 бин, −60 дБ, стиль шреддера — минимальный),
  - восстановление — fill_temporal_max с оракульной маской выреза
    (двумя конфигами: v15 и кап p99+6),
  - метрики: снятая энергия, восстановление уровня на вырезах,
    доля «мёртвых» вырезов (бин вырезан во всех кадрах → tmax пуст),
    STOI/ESTOI.

f0 — от оригинала (оракул, консистентно с оракульной маской).

wav (для прослушивания): N из WAV_NS — вырез и восстановление p99.
"""
import os
import sys

import numpy as np
import librosa
import soundfile as sf
from scipy.ndimage import maximum_filter1d

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import restore as R          # noqa: E402
from evaluate import load    # noqa: E402
from pystoi import stoi      # noqa: E402

SR, N_FFT, HOP = 44100, 704, 176
OUT = 'out/listen/актуальные'
SWEEP = [1, 2, 3, 5, 8, 12, 16]
WAV_NS = [5, 8, 12]          # порядок → номера 21..26
MAXN = 16
os.makedirs(OUT, exist_ok=True)

print('[1] оригинал + пики…', flush=True)
y, _ = librosa.load('original_voice.mp3', sr=None, mono=True)
S = librosa.stft(y, n_fft=N_FFT, hop_length=HOP, win_length=N_FFT,
                 window='hann', center=True)
mag, phase = np.abs(S), np.exp(1j * np.angle(S))
mag_db = 20 * np.log10(mag + R.EPS)
nb, nt = mag.shape
freqs = librosa.fft_frequencies(sr=SR, n_fft=N_FFT)
band = (freqs >= 150) & (freqs < 4000)

rms = librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=HOP)[0]
m = min(len(rms), nt)
speech = rms[:m] > np.percentile(rms[:m], 15)

# пики на кадр считаем один раз, дальше берём первые N
peak_lists = []
for t in np.where(speech)[0]:
    col = mag_db[:, t].copy()
    col[~band] = -200
    idx = [f for f in range(1, nb - 1)
           if col[f] > col[f - 1] and col[f] >= col[f + 1] and col[f] > -60]
    idx.sort(key=lambda f: -col[f])
    chosen = []
    for f in idx:
        if all(abs(f - g) >= 3 for g in chosen):
            chosen.append(f)
        if len(chosen) >= MAXN:
            break
    peak_lists.append((t, chosen))
print(f'    речевых кадров: {len(peak_lists)}', flush=True)

print('[2] f0 (оракул, от оригинала)…', flush=True)
f0 = R.estimate_f0(y, SR, HOP, N_FFT, fmin=75.0)
hg = R.harmonic_gate(f0, nb, nt, SR, N_FFT, width_frac=0.25)

# tmax для диагностики «мёртвых» вырезов (то же окно ±140, что в fill)
tmax_all = maximum_filter1d(mag, size=2 * 140 + 1, axis=1, mode='nearest')

ref16 = load('original_voice.mp3')
sp_band = band[:, None] & speech[None, :]


def cut_mask(n_harm):
    cut = np.zeros_like(mag, dtype=bool)
    for t, chosen in peak_lists:
        for f in chosen[:n_harm]:
            for df in (-1, 0, 1):
                ff = f + df
                if 1 <= ff < nb - 1:
                    cut[ff, t] = True
    return cut


def fill(mag_cut, cut, **kw):
    mn, _ = R.fill_temporal_max(
        mag_cut, cut, tmask=140, band=(150., 8000.), band_taper_oct=2.0,
        sr=SR, gate_db=-45.0, harm_gate=hg,
        qmask_gate_db=-30.0, qmask_tmask=64, p90_cap_db=20.0,
        taper_hi=2.0, **kw)
    return mn


def audio(m):
    a = librosa.istft(m * phase, hop_length=HOP, win_length=N_FFT,
                      window='hann', center=True, length=len(y))
    pk = np.max(np.abs(a))
    if pk > 0:
        a = a / pk * 0.95
    a16 = librosa.resample(a, orig_sr=SR, target_sr=16000)
    n = min(len(a16), len(ref16))
    s = float(stoi(ref16[:n], a16[:n], 16000, extended=False))
    e = float(stoi(ref16[:n], a16[:n], 16000, extended=True))
    return a, s, e


def med_db(m, mask):
    return float(np.median(20 * np.log10(m[mask] + R.EPS)))


wav_i = 0
for N in SWEEP:
    cut = cut_mask(N)
    mag_cut = mag.copy()
    mag_cut[cut] *= 0.001
    e_o = float(np.sum(mag[sp_band] ** 2))
    e_c = float(np.sum(mag_cut[sp_band] ** 2))
    removed = 100 * (1 - e_c / e_o)

    # мёртвые вырезы: tmax не выше пола выреза → бин вырезан всегда
    tmax_db = 20 * np.log10(tmax_all[cut] + R.EPS)
    cut_db = 20 * np.log10(mag_cut[cut] + R.EPS)
    dead = float(np.mean(tmax_db - cut_db < 6.0))

    lvl_o, lvl_c = med_db(mag, cut), med_db(mag_cut, cut)
    gap = lvl_o - lvl_c

    rec = {}
    out = {}
    for tag, kw in (('v15', {}), ('p99', dict(cap_loud_p99_db=6.0))):
        mn = fill(mag_cut, cut, **kw)
        lvl_r = med_db(mn, cut)
        rec[tag] = 100 * (lvl_r - lvl_c) / gap
        out[tag] = mn

    a_cut, s_cut, e_cut = audio(mag_cut)
    a_v, s_v, _ = audio(out['v15'])
    a_p, s_p, e_p = audio(out['p99'])

    print(f'N={N:2d}: снято {removed:4.1f}% энергии | мёртвых {100 * dead:4.1f}% '
          f'| восст. v15 {rec["v15"]:5.0f}% p99 {rec["p99"]:5.0f}% '
          f'| STOI cut {s_cut:.3f} v15 {s_v:.3f} p99 {s_p:.3f} '
          f'| ESTOI cut {e_cut:.3f} p99 {e_p:.3f}', flush=True)

    if N in WAV_NS:
        wav_i += 1
        n1 = 20 + 2 * wav_i - 1
        n2 = 20 + 2 * wav_i
        sf.write(f'{OUT}/{n1:02d}_n{N}_damaged.wav', a_cut, SR)
        sf.write(f'{OUT}/{n2:02d}_n{N}_p99.wav', a_p, SR)
        print(f'    → {n1:02d}_n{N}_damaged.wav, {n2:02d}_n{N}_p99.wav',
              flush=True)

print('\nГотово.')
