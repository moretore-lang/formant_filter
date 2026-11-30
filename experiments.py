#!/usr/bin/env python3
"""
experiments.py — быстрый перебор стратегий восстановления с одной загрузкой аудио.

Нужен, чтобы не гонять evaluate.py на каждый вариант: эталон и повреждённый
файл загружаются один раз, дальше считаются только метрики.

Использование:
  python experiments.py --sweep tmax --thr 18,22,26 --k 8,16,24
  python experiments.py --sweep comb --thr 18,22
  python experiments.py --best out/v12.wav          # сохранить лучший вариант
"""

import argparse
import itertools
import sys

import numpy as np
import librosa
from scipy.ndimage import maximum_filter1d, minimum_filter1d, gaussian_filter1d

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

from pystoi import stoi

SR = 44100
N_FFT = 1024
HOP = 256
EPS = 1e-12


class Ctx:
    """Один раз загруженные данные и функции оценки."""

    def __init__(self, ref_path, damaged_path):
        self.y_ref, _ = librosa.load(ref_path, sr=SR, mono=True)
        self.y, _ = librosa.load(damaged_path, sr=SR, mono=True)
        self.ref16 = librosa.resample(self.y_ref, orig_sr=SR, target_sr=16000)

        S = librosa.stft(self.y, n_fft=N_FFT, hop_length=HOP)
        self.mag = np.abs(S)
        self.phase = np.angle(S)
        self.L = 20 * np.log10(self.mag + EPS)
        self.local_max = maximum_filter1d(self.L, size=31, axis=0, mode='nearest')
        self.results = []

    # -------------------------------------------------- синтез и метрики
    def synth(self, mag):
        return librosa.istft(mag * np.exp(1j * self.phase),
                             hop_length=HOP, n_fft=N_FFT, win_length=N_FFT,
                             length=len(self.y))

    def score(self, mag, tag, save=None):
        y = self.synth(mag)
        a = librosa.resample(y, orig_sr=SR, target_sr=16000)
        n = min(len(a), len(self.ref16))
        a, r = a[:n], self.ref16[:n]

        s = stoi(r, a, 16000, extended=False)
        e = stoi(r, a, 16000, extended=True)

        Mr = librosa.feature.melspectrogram(y=r, sr=16000, n_fft=512,
                                            hop_length=128, n_mels=80)
        Mt = librosa.feature.melspectrogram(y=a, sr=16000, n_fft=512,
                                            hop_length=128, n_mels=80)
        Lr = librosa.power_to_db(Mr + 1e-10)
        Lt = librosa.power_to_db(Mt + 1e-10)
        lm = float(np.sqrt(np.mean((Lr - Lt) ** 2)))
        cc = float(np.corrcoef(Lr.ravel(), Lt.ravel())[0, 1])

        print('%-42s STOI %.3f  ESTOI %.3f  logmel %5.2f  corr %.3f'
              % (tag, s, e, lm, cc))
        self.results.append((s, tag))
        if save:
            import soundfile as sf
            peak = np.max(np.abs(y))
            sf.write(save, y / peak * 0.95 if peak > 0 else y, SR)
            print(f'    -> {save}')
        return s

    def best(self):
        return max(self.results, key=lambda r: r[0]) if self.results else None


# ---------------------------------------------------------------- стратегии

def tmax_repair(ctx, thr, k, gate=None):
    """Провалы заполняются локальным максимумом по времени."""
    notch = ctx.L < (ctx.local_max - thr)
    if gate is not None:
        notch[:, gate] = False
    tmax = maximum_filter1d(ctx.mag, size=2 * k + 1, axis=1, mode='nearest')
    m = ctx.mag.copy()
    m[notch] = np.maximum(m[notch], tmax[notch])
    return m, notch


def tmax_tmin_repair(ctx, thr, k):
    """Провал заполняется серединой временного диапазона (геом. среднее max/min)."""
    notch = ctx.L < (ctx.local_max - thr)
    tmax = maximum_filter1d(ctx.mag, size=2 * k + 1, axis=1, mode='nearest')
    tmin = minimum_filter1d(ctx.mag, size=2 * k + 1, axis=1, mode='nearest')
    m = ctx.mag.copy()
    m[notch] = np.maximum(m[notch], np.sqrt(tmax[notch] * tmin[notch]))
    return m, notch


def tinterp_repair(ctx, thr, max_gap=0):
    """Провал заполняется линейной интерполяцией по времени между целыми кадрами."""
    notch = ctx.L < (ctx.local_max - thr)
    m = ctx.mag.copy()
    nb, nt = m.shape
    idx = np.arange(nt)
    n_fb = 0
    for b in range(nb):
        bad = notch[b]
        good = ~bad
        if not bad.any() or good.sum() < 2:
            continue
        tgt = np.exp(np.interp(idx, idx[good], np.log(m[b, good] + EPS)))
        if max_gap:
            # слишком длинные провалы не интерполируем — оставляем как есть
            runs = np.flatnonzero(np.diff(np.r_[0, bad.astype(int), 0]))
            for s, e in zip(runs[::2], runs[1::2]):
                if e - s > max_gap:
                    tgt[s:e] = m[b, s:e]
                    n_fb += e - s
        m[b, bad] = np.maximum(m[b, bad], tgt[bad])
    return m, notch


def tpct_repair(ctx, thr, k, pct=75.0):
    """Провал заполняется pct-перцентилем по времени (k — полуокно)."""
    from scipy.ndimage import percentile_filter
    notch = ctx.L < (ctx.local_max - thr)
    est = percentile_filter(ctx.mag, percentile=pct, size=(1, 2 * k + 1), mode='nearest')
    m = ctx.mag.copy()
    m[notch] = np.maximum(m[notch], est[notch])
    return m, notch


def comb_repair(ctx, thr, k, tilt_from=500.0, tilt_pow=1.0):
    """
    В провалах ставим не временной max, а гармоническую решётку
    по огибающей временно-починенного спектра.
    """
    m_base, notch = tmax_repair(ctx, thr, k)
    mag = m_base.copy()

    nb = mag.shape[0]
    freqs = librosa.fft_frequencies(sr=SR, n_fft=N_FFT)
    # огибающая: кепстральное сглаживание по частоте (порядок 30)
    Lb = np.log(mag + EPS)
    lifter = np.zeros(N_FFT)
    lifter[:31] = 1
    lifter[-30:] = 1
    env = np.exp(np.fft.rfft(np.fft.irfft(Lb, n=N_FFT, axis=0) * lifter[:, None], axis=0).real)[:nb]

    # F0 по уцелевшей НЧ-полосе
    f0 = librosa.pyin(librosa.resample(ctx.y, orig_sr=SR, target_sr=8000),
                      fmin=60, fmax=400, sr=8000,
                      frame_length=1024, hop_length=HOP * 8000 // SR)[0]
    idx = np.arange(len(f0))
    ok = np.isfinite(f0)
    f0 = np.interp(idx, idx[ok], f0[ok]) if ok.any() else np.full(len(f0), np.nan)
    nt = mag.shape[1]
    f0 = np.pad(f0, (0, max(0, nt - len(f0))))[:nt]

    for t in range(nt):
        if not np.isfinite(f0[t]) or f0[t] < 50:
            continue
        cols = np.flatnonzero(notch[:, t])
        if cols.size == 0:
            continue
        h = 1
        while True:
            f = h * f0[t]
            if f >= freqs[-1]:
                break
            b = int(round(f * N_FFT / SR))
            if not (0 < b < nb - 1):
                break
            tilt = 1.0 / (1.0 + (f / tilt_from) ** tilt_pow)
            amp = env[b, t] * tilt
            for off in (-1, 0, 1):
                j = b + off
                if 0 <= j < nb and notch[j, t]:
                    w = np.exp(-off ** 2 / 2.0)
                    mag[j, t] = np.maximum(mag[j, t], amp * w)
            h += 1
    return mag, notch


def eq_tilt(ctx, mag, db_per_oct, f0=1000.0):
    freqs = librosa.fft_frequencies(sr=SR, n_fft=N_FFT)
    octs = np.maximum(0.0, np.log2(np.maximum(freqs, 1.0) / f0))
    return mag * (10 ** (db_per_oct * octs / 20.0))[:, None]


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref', default='original_voice.mp3')
    ap.add_argument('--damaged', default='damaged_voice.wav')
    ap.add_argument('--sweep', default='tmax',
                    choices=['tmax', 'tmax_tmin', 'comb', 'tinterp', 'tpct'])
    ap.add_argument('--thr', default='18,22,26')
    ap.add_argument('--k', default='8,16,24')
    ap.add_argument('--tilt', default='0', help='дБ/окт для проверки влияния подъёма ВЧ')
    ap.add_argument('--best', default=None)
    args = ap.parse_args()

    ctx = Ctx(args.ref, args.damaged)
    ctx.score(ctx.mag, 'damaged (baseline)')

    thrs = [float(x) for x in args.thr.split(',')]
    ks = [int(x) for x in args.k.split(',')]
    tilts = [float(x) for x in args.tilt.split(',')]

    best_mag, best_tag = None, None

    for thr, k in itertools.product(thrs, ks):
        if args.sweep == 'tmax':
            mag, notch = tmax_repair(ctx, thr, k)
            tag = f'tmax thr{thr:g} k{k}'
        elif args.sweep == 'tmax_tmin':
            mag, notch = tmax_tmin_repair(ctx, thr, k)
            tag = f'tmax*tmin thr{thr:g} k{k}'
        elif args.sweep == 'tinterp':
            mag, notch = tinterp_repair(ctx, thr, max_gap=k)
            tag = f'tinterp thr{thr:g} gap{k}'
        elif args.sweep == 'tpct':
            mag, notch = tpct_repair(ctx, thr, k)
            tag = f'tpct thr{thr:g} k{k}'
        else:
            mag, notch = comb_repair(ctx, thr, k)
            tag = f'comb thr{thr:g} k{k}'

        for tl in tilts:
            m2 = eq_tilt(ctx, mag, tl) if tl else mag
            t2 = tag + (f' tilt{tl:g}' if tl else '')
            s = ctx.score(m2, t2, save=(args.best if (args.best and tl == tilts[-1]) else None))
            if best_mag is None or s > best_mag[0]:
                best_mag, best_tag = (s, m2.copy()), t2

    b = ctx.best()
    print('\nЛУЧШЕЕ: %s  (STOI %.3f)' % (b[1], b[0]))


if __name__ == '__main__':
    main()
