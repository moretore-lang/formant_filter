#!/usr/bin/env python3
"""Диагностика доминирующих гармоник: original vs damaged vs tmax vs кандидаты.
Пики original (150-4000, речевые кадры) — насколько они восстановлены."""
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


def stft_mag_phase(y):
    S = librosa.stft(y[:2086272], n_fft=N_FFT, hop_length=HOP)
    return np.abs(S), np.angle(S)


def main():
    y_o = librosa.load('original_voice.mp3', sr=None, mono=True)[0]
    Mo, Po = stft_mag_phase(y_o)
    Ob = 20 * np.log10(Mo + EPS)
    fr = librosa.fft_frequencies(sr=44100, n_fft=N_FFT)

    cand = {
        'damaged': 'damaged_voice.wav',
        'v15': 'restored_voice_v15.wav',
        'C1cep90': 'out/listen/актуальные/5_C1cep90.wav',
        'N8': 'out/listen/актуальные/9_N8c26Lhg28.wav',
    }
    Ms = {}
    for k, p in cand.items():
        y = librosa.load(p, sr=None, mono=True)[0]
        Ms[k] = stft_mag_phase(y)[0]

    # tmax-потолок от damaged
    y_d = librosa.load('damaged_voice.wav', sr=None, mono=True)[0]
    Md = np.abs(librosa.stft(y_d[:2086272], n_fft=N_FFT, hop_length=HOP))
    tmax = maximum_filter1d(Md, size=2 * 140 + 1, axis=1, mode='nearest')

    # речевые кадры
    rms = librosa.feature.rms(y=y_o, frame_length=N_FFT, hop_length=HOP)[0]
    m = min(len(rms), Ob.shape[1])
    speech = rms[:m] > np.percentile(rms[:m], 15)

    # доминирующие пики original: локальные максимумы 150-4000, топ-5/кадр
    band = (fr >= 150) & (fr < 4000)
    peaks = np.zeros_like(Ob, dtype=bool)
    for t in np.where(speech)[0]:
        col = Ob[:, t].copy()
        col[~band] = -200
        # локальные максимумы с просадкой ≥8 дБ
        idx = []
        for f in range(1, len(col) - 1):
            if col[f] > col[f - 1] and col[f] >= col[f + 1] and col[f] > -60:
                idx.append(f)
        # отбор сепарацией ≥3 бинов, топ-5 по высоте
        idx.sort(key=lambda f: -col[f])
        chosen = []
        for f in idx:
            if all(abs(f - g) >= 3 for g in chosen):
                chosen.append(f)
            if len(chosen) == 5:
                break
        for f in chosen:
            peaks[f, t] = True

    Db = 20 * np.log10(Md + EPS)
    Tb = 20 * np.log10(tmax + EPS)
    print(f'доминирующих пиков: {peaks.sum()} '
          f'(из речевых кадров {speech.sum()})')
    print(f'{"":12} {"orig":>7} {"damaged":>8} {"tmax":>7} {"v15":>7} '
          f'{"C1":>7} {"N8":>7}')
    print(f'{"уровень, дБ":12} {np.median(Ob[peaks]):7.1f} '
          f'{np.median(Db[peaks]):8.1f} {np.median(Tb[peaks]):7.1f} '
          f'{np.median(20*np.log10(Ms["v15"][peaks]+EPS)):7.1f} '
          f'{np.median(20*np.log10(Ms["C1cep90"][peaks]+EPS)):7.1f} '
          f'{np.median(20*np.log10(Ms["N8"][peaks]+EPS)):7.1f}')
    print(f'{"дефицит, дБ":12} {"—":>7} '
          f'{np.median(Db[peaks]-Ob[peaks]):8.1f} '
          f'{np.median(Tb[peaks]-Ob[peaks]):7.1f} '
          f'{np.median(20*np.log10(Ms["v15"][peaks]+EPS)-Ob[peaks]):7.1f} '
          f'{np.median(20*np.log10(Ms["C1cep90"][peaks]+EPS)-Ob[peaks]):7.1f} '
          f'{np.median(20*np.log10(Ms["N8"][peaks]+EPS)-Ob[peaks]):7.1f}')

    # доля пиков, где tmax НЕ дотягивает (ниже original больше чем на 6 дБ)
    print(f'\nпиков, где tmax < original−6 дБ: '
          f'{np.mean(Tb[peaks] < Ob[peaks] - 6):.1%}')
    print(f'пиков, где damaged < original−20 (шилкованы начисто): '
          f'{np.mean(Db[peaks] < Ob[peaks] - 20):.1%}')

    # фаза: расхождение с original на доминирующих пиках (кандидаты)
    print('\nфаза на пиках, circular diff к original, град:')
    for k, p in cand.items():
        y = librosa.load(p, sr=None, mono=True)[0]
        _, P = stft_mag_phase(y)
        d = np.angle(np.exp(1j * (P - Po)))
        print(f'  {k:9s} медиана {np.rad2deg(np.median(np.abs(d[peaks]))):6.1f}  '
              f'p90 {np.rad2deg(np.percentile(np.abs(d[peaks]), 90)):6.1f}')


if __name__ == '__main__':
    main()
