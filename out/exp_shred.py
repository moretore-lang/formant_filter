#!/usr/bin/env python3
"""Исследование v2: ТОТ ЖЕ метод удаления, что в spectral_shredder.py.

Свип по числу гармоник в каждой форманте N ∈ {1,2,3,5,8}:
  - LPC-огибающая кадра (порядок 24) → 8 формант (50–12000 Гц),
  - в каждой форманте — топ-N гармоник ±5 бинов, −60 дБ,
  - сетка шреддера 512/384 — идентична реальному damaged
    (контроль: N=8 → STOI 0.306 = damaged_voice.wav).

Восстановление — штатный конвейер на сетке 704/176:
  detect_notches(win=28, thr=18) + fill_temporal_max (v15 и p99+6),
  f0 — от вырезанного сигнала (как в реальном пайплайне).

Метрики: снятая энергия 150-4000, покрытие вырезов детектором,
восстановление на ГЛУБОКИХ вырезах (провал >30 дБ, оракул-сравнение
с оригиналом), STOI/ESTOI.

Вырез кэшируется в out/regen/shred_n{N}.wav.
wav-пары для прослушивания: damaged vs v15 (27..36).
"""
import os
import sys

import numpy as np
import librosa
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import restore as R                    # noqa: E402
import spectral_shredder as SS         # noqa: E402
from evaluate import load              # noqa: E402
from pystoi import stoi                # noqa: E402

SWEEP = [1, 2, 3, 5, 8]
OUT = 'out/listen/актуальные'
REGEN = 'out/regen'
os.makedirs(OUT, exist_ok=True)
os.makedirs(REGEN, exist_ok=True)

print('[1] оригинал…', flush=True)
y, sr = librosa.load('original_voice.mp3', sr=None, mono=True)
y = y / np.max(np.abs(y)) * 0.95       # та же нормировка, что у вырезов
ref16 = load('original_voice.mp3')


def stft704(sig):
    S = librosa.stft(sig, n_fft=704, hop_length=176, win_length=704,
                     window='hann', center=True)
    return np.abs(S), np.exp(1j * np.angle(S))


mag_o, _ = stft704(y)
mag_o_db = 20 * np.log10(mag_o + R.EPS)
rms = librosa.feature.rms(y=y, frame_length=704, hop_length=176)[0]
m = min(len(rms), mag_o.shape[1])
speech = rms[:m] > np.percentile(rms[:m], 15)
freqs = librosa.fft_frequencies(sr=sr, n_fft=704)
band = (freqs >= 150) & (freqs < 4000)
sp_band = band[:, None] & speech[None, :]
e_orig = float(np.sum(mag_o[sp_band] ** 2))


def stoi_pair(a):
    a16 = librosa.resample(a, orig_sr=sr, target_sr=16000)
    n = min(len(a16), len(ref16))
    s = float(stoi(ref16[:n], a16[:n], 16000, extended=False))
    e = float(stoi(ref16[:n], a16[:n], 16000, extended=True))
    return s, e


yd, _ = librosa.load('damaged_voice.wav', sr=None, mono=True)
s_d, e_d = stoi_pair(yd)
print(f'    damaged_voice.wav (реальный): STOI {s_d:.3f} ESTOI {e_d:.3f}',
      flush=True)


def shred(n_harm):
    """Идентично spectral_shredder.process_audio с num_harmonics=N."""
    path = f'{REGEN}/shred_n{n_harm}.wav'
    if os.path.exists(path):
        y2, _ = librosa.load(path, sr=None, mono=True)
        print(f'    кэш: {path}', flush=True)
        return y2
    S = librosa.stft(y, n_fft=512, hop_length=384, win_length=512,
                     window='hann', center=True)
    mag = np.abs(S).copy()
    phase = np.exp(1j * np.angle(S))
    frames = librosa.util.frame(y, frame_length=512, hop_length=384)
    gain = 10 ** (-60 / 20.0)
    for i in range(min(S.shape[1], frames.shape[1])):
        f = frames[:, i]
        if np.sum(f * f) < 1e-8:
            continue
        env = SS.compute_lpc_envelope(f, sr, 512, 24)
        fbins = SS.find_formant_peaks(env, sr, 512, num_formants=8,
                                      min_freq=50, max_freq=12000)
        for fb in fbins:
            hb = SS.find_harmonics_in_formant_region(
                mag[:, i], fb, 512, num_harmonics=n_harm, neighborhood=5)
            for h in hb:
                mag[h, i] *= gain
    y2 = librosa.istft(mag * phase, hop_length=384, win_length=512,
                       window='hann', length=len(y))
    pk = np.max(np.abs(y2))
    if pk > 0:
        y2 = y2 / pk * 0.95
    sf.write(path, y2, sr)
    return y2


def restore(y2, f0, **kw):
    S2 = librosa.stft(y2, n_fft=704, hop_length=176, win_length=704,
                      window='hann', center=True)
    mag = np.abs(S2)
    phase = np.exp(1j * np.angle(S2))
    mag_db = 20 * np.log10(mag + R.EPS)
    notch = R.detect_notches(mag_db, win=28, thr=18.0)[0]
    hg = R.harmonic_gate(f0, *mag.shape, sr, 704, width_frac=0.25)
    mn, _ = R.fill_temporal_max(
        mag, notch, tmask=140, band=(150., 8000.), band_taper_oct=2.0,
        sr=sr, gate_db=-45.0, harm_gate=hg,
        qmask_gate_db=-30.0, qmask_tmask=64, p90_cap_db=20.0,
        taper_hi=2.0, **kw)
    a = librosa.istft(mn * phase, hop_length=176, win_length=704,
                      window='hann', center=True, length=len(y))
    pk = np.max(np.abs(a))
    if pk > 0:
        a = a / pk * 0.95
    return a, notch


print(f'{"N":>3} {"снято":>6} {"покр":>5} {"восст":>6} | '
      f'{"STOI вырез":>10} {"v15":>6} {"p99":>6} | '
      f'{"ESTOI вырез":>11} {"v15":>6} {"p99":>6}', flush=True)

for i, N in enumerate(SWEEP):
    y2 = shred(N)
    mag_s, _ = stft704(y2)
    mag_s_db = 20 * np.log10(mag_s + R.EPS)
    removed = 100 * (1 - float(np.sum(mag_s[sp_band]**2)) / e_orig)

    deep = (mag_o_db - mag_s_db > 30) & (mag_o_db > -50) & sp_band

    f0 = R.estimate_f0(y2, sr, 176, 704, fmin=75.0)
    a_v, notch = restore(y2, f0)
    a_p, _ = restore(y2, f0, cap_loud_p99_db=6.0)

    cov = float(np.mean(notch[deep])) if deep.sum() else float('nan')

    # восстановление на ГЛУБОКИХ вырезах (оракул-сравнение с оригиналом)
    mag_v, _ = stft704(a_v)
    mag_p, _ = stft704(a_p)
    lo, lc = (float(np.median(20*np.log10(mag_o[deep] + R.EPS))),
              float(np.median(20*np.log10(mag_s[deep] + R.EPS))))
    lv = float(np.median(20*np.log10(mag_v[deep] + R.EPS)))
    lp = float(np.median(20*np.log10(mag_p[deep] + R.EPS)))
    gap = lo - lc
    rec_v = 100 * (lv - lc) / gap
    rec_p = 100 * (lp - lc) / gap

    s_s, e_s = stoi_pair(y2)
    s_v, e_v = stoi_pair(a_v)
    s_p, e_p = stoi_pair(a_p)

    print(f'{N:>3} {removed:5.1f}% {100*cov:4.0f}% {rec_v:5.0f}% | '
          f'{s_s:10.3f} {s_v:6.3f} {s_p:6.3f} | '
          f'{e_s:11.3f} {e_v:6.3f} {e_p:6.3f}', flush=True)

    n1 = 27 + 2 * i
    n2 = 28 + 2 * i
    sf.write(f'{OUT}/{n1:02d}_s{N}_damaged.wav', y2, sr)
    sf.write(f'{OUT}/{n2:02d}_s{N}_v15.wav', a_v, sr)
    old = f'{OUT}/{n2:02d}_s{N}_p99.wav'
    if os.path.exists(old):
        os.remove(old)

print('\nГотово. Пары: damaged vs v15 (27..36).')
