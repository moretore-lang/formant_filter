#!/usr/bin/env python3
"""Диагностика разборчивости: спектрограммы + структурные метрики.

Вопросы:
  1) похожа ли спектрограмма v15 на original (формантные пики/переходы)?
  2) сколько «ложных» провалов (глубоких и в original) мы заливаем?
  3) какова доля энергии заливки в речевых кадрах?
  4) корреляция огибающих по полосам (где теряется речь)?
"""
import os
import sys

import numpy as np
import librosa
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import restore as R
from evaluate import load, align

N_FFT, HOP = 704, 176


def load44(p):
    y, sr = librosa.load(p, sr=None, mono=True)
    return y, sr


def db(x):
    return 20 * np.log10(x + R.EPS)


# ---------------------------------------------------------------- спектрограммы
def spectrograms():
    files = [('original', 'original_voice.mp3'),
             ('damaged', 'damaged_voice.wav'),
             ('v14', 'restored_voice_v14.wav'),
             ('v15', 'restored_voice_v15.wav')]
    sigs = [(n, load44(p)) for n, p in files]

    # полный файл + зум на участок речи
    for tag, (t0, t1) in [('full', (0, 47)), ('zoom', (5.0, 11.0))]:
        fig, axes = plt.subplots(len(sigs), 1, figsize=(14, 10), sharex=True)
        for ax, (name, (y, sr)) in zip(axes, sigs):
            S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
            D = librosa.amplitude_to_db(S, ref=np.max)
            times = librosa.times_like(D, sr=sr, hop_length=512)
            im = ax.imshow(D, origin='lower', aspect='auto', cmap='magma',
                           vmin=-70, vmax=0,
                           extent=[times[0], times[-1], 0, sr / 2])
            ax.set_ylim(0, 4500)
            ax.set_ylabel(name)
            ax.axvline(t0, color='cyan', lw=0.5)
            ax.axvline(t1, color='cyan', lw=0.5)
        axes[-1].set_xlabel('time, s')
        fig.suptitle(f'spectrograms 0–4.5 kHz ({tag})')
        fig.tight_layout()
        out = f'out/intel_spec_{tag}.png'
        fig.savefig(out, dpi=110)
        plt.close(fig)
        print(f'[ok] {out}')


# ---------------------------------------------------------------- F0
def f0_coverage():
    for name, p in [('original', 'original_voice.mp3'),
                    ('damaged', 'damaged_voice.wav')]:
        y, sr = load44(p)
        f0 = R.estimate_f0(y, sr, HOP, N_FFT, fmin=75.0)
        ok = np.isfinite(f0) & (f0 >= 55)
        print(f'F0 raw {name}: покрытие {ok.mean():.2f}')


# ---------------------------------------------------------------- ложные провалы
def false_notches():
    y_d, sr = load44('damaged_voice.wav')
    y_o, _ = load44('original_voice.mp3')
    n = min(len(y_d), len(y_o))
    y_d, y_o = y_d[:n], y_o[:n]

    S_d = np.abs(librosa.stft(y_d, n_fft=N_FFT, hop_length=HOP))
    S_o = np.abs(librosa.stft(y_o, n_fft=N_FFT, hop_length=HOP))
    nd = min(S_d.shape[1], S_o.shape[1])
    S_d, S_o = S_d[:, :nd], S_o[:, :nd]
    Db, Ob = db(S_d), db(S_o)

    notch, _ = R.detect_notches(Db, win=28, thr=18.0)
    # ложный: бин и в original глубже локального максимума на thr
    lmax_o = __import__('scipy.ndimage', fromlist=['maximum_filter1d']) \
        .maximum_filter1d(Ob, size=28, axis=0, mode='nearest')
    natural_o = Ob < (lmax_o - 18.0)

    print(f'notch-бинов: {notch.mean() * 100:.1f}% кадров-событий')
    print(f'  из них «ложные» (и original там глубокий): '
          f'{(notch & natural_o).sum() / max(notch.sum(), 1) * 100:.1f}%')
    print(f'  истинные (original там был высоким):       '
          f'{(notch & ~natural_o).sum() / max(notch.sum(), 1) * 100:.1f}%')
    # насколько original глубокий в «ложных»
    if (notch & natural_o).any():
        print(f'  median dB original в ложных: '
              f'{np.median(Ob[notch & natural_o]):.1f}')
    if (notch & ~natural_o).any():
        print(f'  median dB original в истинных: '
              f'{np.median(Ob[notch & ~natural_o]):.1f}')


# ---------------------------------------------------------------- заливка
def fill_share():
    sys.path.insert(0, os.path.join(ROOT, 'out'))
    import harness_v15 as H
    cfg = dict(H.BASE, **H.CASES['p90s+20 hw0.25 g45 q30t64'])
    c = H.ctx()
    mag, f0 = c['mag'], c['f0_raw']
    nb, nt = mag.shape
    notch = R.detect_notches(c['mag_db'], win=28, thr=18.0)[0]
    hg = R.harmonic_gate(f0, nb, nt, c['sr'], H.N_FFT, width_frac=0.25)
    # повторяем шаги build, но запоминаем sel и уровни
    import types
    # проще: вычислить sel вручную как в fill_temporal_max
    w = R.band_weight(c['freqs'], (150.0, 8000.0), 2.0)
    w = w * np.clip(1.0 - np.log2(np.maximum(c['freqs'], 1.0) / 8000.0)
                    / 2.0, 0.0, 1.0)
    sel = notch & (w[:, None] > 0)
    frame_db = c['frame_db']
    sel[:, frame_db < frame_db.max() + (-45.0)] = False

    mag_new, stats = R.fill_temporal_max(
        mag, notch, tmask=140, band=(150.0, 8000.0), band_taper_oct=2.0,
        sr=c['sr'], gate_db=-45.0, harm_gate=hg,
        qmask_gate_db=-30.0, qmask_tmask=64, p90_cap_db=20.0)

    speech = frame_db > frame_db.max() + (-25.0)  # громкая речь
    e_fill = (mag_new[sel] ** 2).sum()
    e_out = (mag_new ** 2).sum()
    print(f'доля энергии заливки во всём выходе: {e_fill / e_out * 100:.1f}%')
    if speech.any():
        sel_s = sel[:, speech]
        e_fs = (mag_new[:, speech][sel_s] ** 2).sum()
        e_os = (mag_new[:, speech] ** 2).sum()
        print(f'доля энергии заливки в громких речевых кадрах: '
              f'{e_fs / e_os * 100:.1f}%')
        # уровень заливки относительно уцелевших бинов того же кадра
        surv = (~sel)[:, speech]
        lvl_fill = 10 * np.log10((mag_new[:, speech][sel_s] ** 2).mean()
                                 + R.EPS)
        lvl_surv = 10 * np.log10((mag[:, speech][surv] ** 2).mean() + R.EPS)
        print(f'средний уровень заливки {lvl_fill:.1f} дБ, '
              f'уцелевших бинов {lvl_surv:.1f} дБ '
              f'(разница {lvl_fill - lvl_surv:+.1f})')


# ---------------------------------------------------------------- полосовые огибающие
def band_env():
    ref = load('original_voice.mp3')
    bands = [(150, 400), (400, 800), (800, 1600), (1600, 3200), (3200, 4300)]
    sigs = {'damaged': 'damaged_voice.wav',
            'v14': 'restored_voice_v14.wav',
            'v15': 'restored_voice_v15.wav'}
    envs_ref = {}
    S_r = np.abs(librosa.stft(ref, n_fft=512, hop_length=256))
    fr = librosa.fft_frequencies(sr=16000, n_fft=512)
    for lo, hi in bands:
        m = (fr >= lo) & (fr < hi)
        envs_ref[(lo, hi)] = np.sqrt((S_r[m] ** 2).sum(axis=0))
    n_ref = len(ref)

    for name, path in sigs.items():
        y = load(path)
        n = min(len(y), n_ref)
        S = np.abs(librosa.stft(y[:n], n_fft=512, hop_length=256))
        row = []
        for lo, hi in bands:
            m = (fr >= lo) & (fr < hi)
            e = np.sqrt((S[m] ** 2).sum(axis=0))
            er = envs_ref[(lo, hi)][:len(e)]
            a, b = e[:min(len(e), len(er))], er[:min(len(e), len(er))]
            # log-envelope correlation (STOI-like)
            c = np.corrcoef(np.log(a + 1e-9), np.log(b + 1e-9))[0, 1]
            row.append(f'{lo}-{hi}: {c:.3f}')
        print(f'{name:8s} ' + '  '.join(row))


if __name__ == '__main__':
    print('== спектрограммы ==')
    spectrograms()
    print('== F0 ==')
    f0_coverage()
    print('== провалы ==')
    false_notches()
    print('== заливка ==')
    fill_share()
    print('== полосовые огибающие ==')
    band_env()
