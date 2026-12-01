#!/usr/bin/env python3
"""Диагностика шума: уровни по полосам в речи и паузах.
original / damaged / v15 — все пик-нормализованы 0.95 (как деливераблы)."""
import os
import sys

import numpy as np
import librosa

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

BANDS = [(20, 150), (150, 400), (400, 1500), (1500, 4000), (4000, 8000)]
N_FFT, HOP = 704, 176


def load_norm(path, peak=0.95):
    y = librosa.load(path, sr=None, mono=True)[0]
    p = np.max(np.abs(y))
    if p > 0:
        y = y / p * peak
    return y


def band_db(S2, fr, lo, hi):
    m = (fr >= lo) & (fr < hi)
    # средняя мощность в полосе (на бин)
    return 10 * np.log10(np.mean(S2[m], axis=0) + 1e-14)


def main():
    files = {
        'original': 'original_voice.mp3',
        'damaged': 'damaged_voice.wav',
        'v15': 'restored_voice_v15.wav',
    }
    ys = {k: load_norm(v) for k, v in files.items()}
    n = min(len(y) for y in ys.values())
    ys = {k: y[:n] for k, y in ys.items()}

    S = {k: np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP)) ** 2
         for k, y in ys.items()}
    fr = librosa.fft_frequencies(sr=44100, n_fft=N_FFT)

    # паузы/речь — по original (15% самых тихих кадров, как в evaluate)
    rms_o = librosa.feature.rms(y=ys['original'], frame_length=N_FFT,
                                hop_length=HOP)[0]
    m = min(len(rms_o), S['original'].shape[1])
    quiet = rms_o[:m] <= np.percentile(rms_o[:m], 15)
    speech = ~quiet
    print(f'кадров: пауз {quiet.sum()}, речи {speech.sum()}\n')

    print(f'{"полоса":>12} | {"РЕЧЬ, дБ":^26} | {"ПАУЗЫ, дБ":^26}')
    print(f'{"":>12} | {"orig":>7} {"damaged":>8} {"v15":>7} {"Δv15":>6} | '
          f'{"orig":>7} {"damaged":>8} {"v15":>7} {"Δv15":>6}')
    for lo, hi in BANDS:
        row = []
        for k in ('original', 'damaged', 'v15'):
            b = band_db(S[k], fr, lo, hi)
            row.append((10 * np.log10(np.mean(10 ** (b[speech] / 10)) + 1e-14),
                        10 * np.log10(np.mean(10 ** (b[quiet] / 10)) + 1e-14)))
        o_s, d_s, v_s = row[0][0], row[1][0], row[2][0]
        o_q, d_q, v_q = row[0][1], row[1][1], row[2][1]
        print(f'{lo:5d}-{hi:<6d} | {o_s:7.1f} {d_s:8.1f} {v_s:7.1f} '
              f'{v_s - o_s:+6.1f} | {o_q:7.1f} {d_q:8.1f} {v_q:7.1f} '
              f'{v_q - o_q:+6.1f}')

    # общий уровень речевых кадров (time-domain rms по маске)
    print()
    for k, y in ys.items():
        r = librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=HOP)[0]
        m = min(len(r), len(speech))
        sp = 20 * np.log10(np.mean(r[:m][speech[:m]]) + 1e-12)
        pq = 20 * np.log10(np.mean(r[:m][quiet[:m]]) + 1e-12)
        print(f'{k:9s} rms речи {sp:6.1f} дБ, пауз {pq:6.1f} дБ, '
              f'разница {sp - pq:5.1f} дБ')

    # где живёт пик (вообще)? — не залипают ли шумовые всплески на пик
    for k, y in ys.items():
        i = int(np.argmax(np.abs(y)))
        print(f'{k:9s} пик в {i / 44100:6.2f} с, доля кадров с '
              f'амплитудой > 0.5·пика: {np.mean(np.abs(y) > 0.5 * 0.95):.3f}')


if __name__ == '__main__':
    main()
