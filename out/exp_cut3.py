#!/usr/bin/env python3
"""Контрольный эксперимент «начало»: вырезаем из оригинала только
топ-3 доминирующие гармоники в речевом кадре (стиль шреддера: ±1 бин,
−60 дБ) и пробуем восстановить нашим конвейером.

Маска вырезов известна точно (оракул) — изолируем способность
заливки восстанавливать дыры, без детектора notches.

Выход:
  out/listen/актуальные/18_cut3_damaged.wav — оригинал с вырезами
  out/listen/актуальные/19_cut3_v15fill.wav — восстановление (v15)
  out/listen/актуальные/20_cut3_p99.wav     — восстановление (p99+6)
"""
import os
import sys

import numpy as np
import librosa
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import restore as R          # noqa: E402
from evaluate import load    # noqa: E402
from pystoi import stoi      # noqa: E402

SR, N_FFT, HOP = 44100, 704, 176
OUT = 'out/listen/актуальные'
os.makedirs(OUT, exist_ok=True)

print('[1] оригинал…', flush=True)
y, _ = librosa.load('original_voice.mp3', sr=None, mono=True)
S = librosa.stft(y, n_fft=N_FFT, hop_length=HOP, win_length=N_FFT,
                 window='hann', center=True)
mag, phase = np.abs(S), np.exp(1j * np.angle(S))
mag_db = 20 * np.log10(mag + R.EPS)
nb, nt = mag.shape
freqs = librosa.fft_frequencies(sr=SR, n_fft=N_FFT)
band = (freqs >= 150) & (freqs < 4000)

# речевые кадры (15% самых тихих — паузы)
rms = librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=HOP)[0]
m = min(len(rms), nt)
speech = rms[:m] > np.percentile(rms[:m], 15)

# ------------------------------------------------- топ-3 пика на кадр
print('[2] вырезка топ-3 доминирующих гармоник…', flush=True)
cut = np.zeros_like(mag, dtype=bool)
n_peaks = 0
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
        if len(chosen) == 3:
            break
    for f in chosen:
        n_peaks += 1
        for df in (-1, 0, 1):          # ±1 бин, как в шреддере (±5 при 512)
            ff = f + df
            if 1 <= ff < nb - 1:
                cut[ff, t] = True

mag_cut = mag.copy()
mag_cut[cut] *= 0.001                 # −60 дБ

sp_band = band[:, None] & speech[None, :]
e_orig = float(np.sum(mag[sp_band] ** 2))
e_cut = float(np.sum(mag_cut[sp_band] ** 2))
print(f'    пиков: {n_peaks}, бинов вырезано: {int(cut.sum())}, '
      f'энергии 150-4000 (речь) снято: {100 * (1 - e_cut / e_orig):.1f}%',
      flush=True)

# ------------------------------------------- восстановление (оракул)
print('[3] f0 + заливка…', flush=True)
y_cut = librosa.istft(mag_cut * phase, hop_length=HOP, win_length=N_FFT,
                      window='hann', center=True, length=len(y))
f0 = R.estimate_f0(y_cut, SR, HOP, N_FFT, fmin=75.0)
hg = R.harmonic_gate(f0, nb, nt, SR, N_FFT, width_frac=0.25)


def fill(harm_gate=hg, **kw):
    mn, st = R.fill_temporal_max(
        mag_cut, cut, tmask=140, band=(150., 8000.), band_taper_oct=2.0,
        sr=SR, gate_db=-45.0, harm_gate=harm_gate,
        qmask_gate_db=-30.0, qmask_tmask=64, p90_cap_db=20.0,
        taper_hi=2.0, **kw)
    return mn, st


mn_v15, st_v15 = fill()
mn_p99, st_p99 = fill(cap_loud_p99_db=6.0)
print(f'    заполнено бинов: v15 {st_v15["frac"]:.3f} '
      f'p99 {st_p99["frac"]:.3f}', flush=True)

# ------------------------------------------------- восстановление, дБ
def med(m):
    return float(np.median(20 * np.log10(m[cut] + R.EPS)))


print('[4] уровень на вырезанных бинах (медиана, дБ):')
print(f'    orig {med(mag):6.1f} | cut {med(mag_cut):6.1f} '
      f'| v15 {med(mn_v15):6.1f} | p99 {med(mn_p99):6.1f}')
rec_v15 = med(mn_v15) - med(mag_cut)
rec_p99 = med(mn_p99) - med(mag_cut)
gap = med(mag) - med(mag_cut)
print(f'    восстановлено от разрыва {gap:.1f} дБ: '
      f'v15 {100 * rec_v15 / gap:.0f}%  p99 {100 * rec_p99 / gap:.0f}%')

# ----------------------------------------------------------- wav + STOI
print('[5] wav + STOI…', flush=True)
ref16 = load('original_voice.mp3')
results = {}
for name, m, fname in [
        ('cut3 (вырезано)', mag_cut, '18_cut3_damaged.wav'),
        ('cut3+v15', mn_v15, '19_cut3_v15fill.wav'),
        ('cut3+p99', mn_p99, '20_cut3_p99.wav')]:
    a = librosa.istft(m * phase, hop_length=HOP, win_length=N_FFT,
                      window='hann', center=True, length=len(y))
    pk = np.max(np.abs(a))
    if pk > 0:
        a = a / pk * 0.95
    sf.write(f'{OUT}/{fname}', a, SR)
    a16 = librosa.resample(a, orig_sr=SR, target_sr=16000)
    n = min(len(a16), len(ref16))
    s = float(stoi(ref16[:n], a16[:n], 16000, extended=False))
    e = float(stoi(ref16[:n], a16[:n], 16000, extended=True))
    results[name] = (s, e)
    print(f'    {name:<16} STOI {s:.4f} ESTOI {e:.4f}  → {fname}')

print('\nГотово. Слушать: 18 (вырез) → 19 (v15) → 20 (p99).')
