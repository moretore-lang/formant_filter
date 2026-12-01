#!/usr/bin/env python3
"""
Компактный стенд v15: кэширует STFT/F0 damaged-файла и считает по
конфигурации STOI/ESTOI/log-mel + перцептивные метрики шума пауз.

Алгоритм заливки — тот же код, что в restore.py (restore.py с дефолтами
= конфиг 'p90s+20 hw0.25 g45 q30t64'): стенд лишь перебирает параметры
без записи wav. Сверка restore.py ↔ стенд: out/verify_v15.py.

Перцептивные метрики (считаются на 16 кГц, паузы = 15% самых тихих кадров
по ЭТАЛОНУ original_voice.mp3):
  pause_db   — уровень пауз относительно громких кадров, дБ
               (эталон ≈ -33, damaged ≈ -35, v14 ≈ -12; ближе к эталону лучше)
  warble     — межкадровая изменчивость уровня полос 200–4000 Гц в паузах,
               дБ (эталон ≈ 22.3; музыкальный шум v14 ≈ 32; порог ≤ 22.27)

Использование:
  python out/harness_v15.py                # весь фронтир
  python out/harness_v15.py --only q30t64  # точечный тест
  python out/harness_v15.py --refs         # + метрики original/damaged
"""
import os
import sys
import time
import argparse

import numpy as np
import librosa

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import restore as R
from evaluate import load
from pystoi import stoi

SR = 44100
N_FFT = 704
HOP = 176

_t0 = time.time()


def log(msg):
    print(f'[{time.time() - _t0:6.1f}s] {msg}', flush=True)


# ---------------------------------------------------------------- кэш
CACHE = {}


def ctx():
    if 'mag' in CACHE:
        return CACHE
    log('загрузка данных…')
    ref16 = load(os.path.join(ROOT, 'original_voice.mp3'))
    y, sr = librosa.load(os.path.join(ROOT, 'damaged_voice.wav'),
                         sr=None, mono=True)
    S = librosa.stft(y, n_fft=N_FFT, hop_length=HOP, win_length=N_FFT,
                     window='hann', center=True)
    mag = np.abs(S)
    phase = np.exp(1j * np.angle(S))
    mag_db = 20 * np.log10(mag + R.EPS)

    log('pYIN…')
    f0_raw = R.estimate_f0(y, sr, HOP, N_FFT, fmin=75.0)

    frame_db = 20 * np.log10(np.mean(mag, axis=0) + R.EPS)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)

    # паузы/громкость по эталону (на 16 кГц, совпадает с evaluate.py)
    rms_ref = librosa.feature.rms(y=ref16, hop_length=256)[0]
    quiet_ref = rms_ref < np.percentile(rms_ref, 15)

    CACHE.update(dict(y=y, sr=sr, mag=mag, phase=phase, mag_db=mag_db,
                      f0_raw=f0_raw, frame_db=frame_db, freqs=freqs,
                      ref16=ref16, quiet_ref=quiet_ref))
    log(f'готово: mag {mag.shape}, voiced(pYIN raw) '
        f'{np.mean(np.isfinite(f0_raw) & (f0_raw >= 55)):.2f}')
    return CACHE


ENV_CACHE = {}


def get_env(c):
    """LPC-огибающие кадров (кэшируются, считаются один раз)."""
    if 'env' not in ENV_CACHE:
        log('LPC-огибающие кадров…')
        ENV_CACHE['env'] = R.frame_envelopes(c['y'], c['sr'], N_FFT, HOP,
                                             order=24)
        log(f'готово: env {ENV_CACHE["env"].shape}')
    return ENV_CACHE['env']


# ---------------------------------------------------------------- конфиг
def build(cfg):
    """Заливка по конфигу — те же функции restore.py, без записи wav."""
    c = ctx()
    mag, phase, f0 = c['mag'], c['phase'], c['f0_raw']
    nb, nt = mag.shape

    notch = R.detect_notches(c['mag_db'], win=cfg.get('win', 28),
                             thr=cfg.get('thr', 18.0))[0]
    hg = R.harmonic_gate(f0, nb, nt, c['sr'], N_FFT,
                         width_frac=cfg.get('harm_width', 0.25))
    if cfg.get('no_hg'):
        hg = None
    env = get_env(c) if cfg.get('fill_env') else None

    mag_new, stats = R.fill_temporal_max(
        mag, notch,
        tmask=cfg.get('tmask', 140),
        band=(cfg.get('band_lo', 150.0), cfg.get('band_hi', 8000.0)),
        band_taper_oct=cfg.get('taper_lo', 2.0),
        sr=c['sr'], gate_db=cfg.get('gate_db', -45.0),
        harm_gate=hg,
        qmask_gate_db=cfg.get('qmask_gate_db'),
        qmask_tmask=cfg.get('qmask_tmask', 64),
        p90_cap_db=cfg.get('p90_cap_db'),
        taper_hi=cfg.get('taper_hi', 2.0),
        env=env, env_mode=cfg.get('fill_env') or 'replace',
        cep_smooth=cfg.get('cep_smooth'),
        hi_gate_db=cfg.get('hi_gate_db'),
        hi_split_hz=cfg.get('hi_split_hz'),
        p90_cap_loud_db=cfg.get('p90_cap_loud_db'),
        p90_loud_gate_db=cfg.get('p90_loud_gate_db', -25.0),
        cap_loud_p99_db=cfg.get('cap_loud_p99_db'),
        lvl_adapt=cfg.get('lvl_adapt', False),
        lvl_gamma=cfg.get('lvl_gamma', 1.0))

    a = librosa.istft(mag_new * phase, hop_length=HOP, win_length=N_FFT,
                      window='hann', center=True, length=len(c['y']))
    tilt = cfg.get('out_tilt_db')
    if tilt:
        # выходной баланс: подъём 400-4000 (голос) относительно баса/шипа
        S = librosa.stft(a, n_fft=1024, hop_length=256)
        f = librosa.fft_frequencies(sr=c['sr'], n_fft=1024)
        g = np.clip(np.log2(np.maximum(f, 1.0) / 300.0) / 1.5, 0.0, 1.0)
        g = g * np.clip(1.0 - np.log2(np.maximum(f, 1.0) / 6000.0) / 2.0,
                        0.0, 1.0)
        a = librosa.istft(S * (10.0 ** (tilt * g / 20.0))[ :, None],
                          hop_length=256, win_length=1024, window='hann',
                          center=True, length=len(a))
    peak = np.max(np.abs(a))
    if peak > 0:
        a = a / peak * 0.95

    voiced = np.isfinite(f0) & (f0 >= 55)
    return a, dict(voiced=float(voiced.mean()),
                   filled=float(stats['frac']))


# ---------------------------------------------------------------- метрики
def perceptual(a16, ref16, quiet_ref):
    n = min(len(a16), len(ref16))
    a, q = a16[:n], quiet_ref[:n]
    rms = librosa.feature.rms(y=a, hop_length=256)[0]
    m = min(len(rms), len(q))
    rms, q = rms[:m], q[:m]
    loud_rms = rms[~q].mean() if (~q).any() else 1e-9
    pause_db = 20 * np.log10((rms[q].mean() + 1e-12) / (loud_rms + 1e-12))

    # warble: межкадровая изменчивость уровня полос в паузах, дБ
    S = np.abs(librosa.stft(a, n_fft=512, hop_length=256))
    m = min(S.shape[1], len(q))
    S, qq = S[:, :m], q[:m]
    if qq.sum() < 5:
        return pause_db, float('nan')
    L = 20 * np.log10(S[:, qq] + 1e-12)
    fr = librosa.fft_frequencies(sr=16000, n_fft=512)
    L = L[(fr >= 200) & (fr <= 4000)]
    warble = float(np.mean(np.std(L, axis=1)))
    return pause_db, warble


def score(cfg, keep_audio=False):
    c = ctx()
    a, info = build(cfg)
    a16 = librosa.resample(a, orig_sr=SR, target_sr=16000)
    ref16 = c['ref16']
    n = min(len(a16), len(ref16))
    s = float(stoi(ref16[:n], a16[:n], 16000, extended=False))
    e = float(stoi(ref16[:n], a16[:n], 16000, extended=True))

    M_r = librosa.feature.melspectrogram(y=ref16[:n], sr=16000, n_fft=512,
                                         hop_length=128, n_mels=80)
    M_a = librosa.feature.melspectrogram(y=a16[:n], sr=16000, n_fft=512,
                                         hop_length=128, n_mels=80)
    L_r = librosa.power_to_db(M_r + 1e-10)
    L_a = librosa.power_to_db(M_a + 1e-10)
    logmel = float(np.sqrt(np.mean((L_r - L_a) ** 2)))

    pdb, warble = perceptual(a16, ref16, c['quiet_ref'])
    out = dict(stoi=s, estoi=e, logmel=logmel, pause_db=pdb,
               warble=warble, **info)
    if keep_audio:
        out['audio'] = a
    return out


def fmt(r, name):
    return (f'{name:<34} STOI {r["stoi"]:.4f} ESTOI {r["estoi"]:.4f} '
            f'logmel {r["logmel"]:5.2f} pause {r["pause_db"]:6.1f}дБ '
            f'warble {r["warble"]:5.2f}дБ voiced {r["voiced"]:.2f}')


# ---------------------------------------------------------------- кейсы
# База = выбранная конфигурация v15 (restore.py по умолчанию).
BASE = dict(thr=18.0, win=28, tmask=140, harm_width=0.25, gate_db=-45.0,
            qmask_gate_db=-30.0, qmask_tmask=64, p90_cap_db=20.0,
            taper_hi=2.0)

CASES = {
    # эталон происхождения: v14 (без потолка и q-маски)
    'v14 (текущий)': dict(harm_width=0.075, gate_db=-60.0,
                          qmask_gate_db=None, p90_cap_db=None),
    # выбранный финал v15: паузы ≈ оригинал, макс. ESTOI
    'p90s+20 hw0.25 g45 q30t64':
        dict(p90_cap_db=20.0, harm_width=0.25, gate_db=-45.0,
             qmask_gate_db=-30.0, qmask_tmask=64),
    # фронтир маржи при окне ±64 (README: маржа → паузы/STOI)
    'p90s+19 hw0.25 g45 q30t64': dict(p90_cap_db=19.0),
    'p90s+21 hw0.25 g45 q30t64': dict(p90_cap_db=21.0),
    'p90s+22 hw0.25 g45 q30t64': dict(p90_cap_db=22.0),
    'p90s+23 hw0.25 g45 q30t64': dict(p90_cap_db=23.0),
    'p90s+24 hw0.25 g45 q30t64': dict(p90_cap_db=24.0),
    # фронтир окна q-маски (компромисс паузы/STOI)
    'p90s+18 hw0.25 g45 q30t32': dict(p90_cap_db=18.0, qmask_tmask=32),
    'p90s+20 hw0.25 g45 q30t32': dict(p90_cap_db=20.0, qmask_tmask=32),
    'p90s+18 hw0.25 g45 q30t48': dict(p90_cap_db=18.0, qmask_tmask=48),
    'p90s+20 hw0.25 g45 q30t48': dict(p90_cap_db=20.0, qmask_tmask=48),
    'p90s+22 hw0.25 g45 q30t48': dict(p90_cap_db=22.0, qmask_tmask=48),
    'p90s+24 hw0.25 g45 q30t48': dict(p90_cap_db=24.0, qmask_tmask=48),
    'p90s+20 hw0.25 g45 q30t80': dict(p90_cap_db=20.0, qmask_tmask=80),
    'p90s+24 hw0.25 g45 q30t96': dict(p90_cap_db=24.0, qmask_tmask=96),
    'p90s+24 hw0.25 g45 q30t128': dict(p90_cap_db=24.0, qmask_tmask=128),
    # альтернативы: порог выреза, ширина маски, гейт
    'p90s+22 hw0.25 g45 q30t48 thr14':
        dict(p90_cap_db=22.0, qmask_tmask=48, thr=14.0),
    'p90s+24 hw0.3 g45 q30t32':
        dict(p90_cap_db=24.0, qmask_tmask=32, harm_width=0.3),
    'p90s+24 hw0.25 g40 q30t32':
        dict(p90_cap_db=24.0, qmask_tmask=32, gate_db=-40.0),
    # ---- v16-кандидаты на разборчивость (слушать!):
    # короткое окно заимствования — свежесть переходов/взрывных
    'S16': dict(tmask=16),
    'S32': dict(tmask=32),
    'S64': dict(tmask=64),
    # LPC-огибающая кадра — структура формы, уровень от tmax
    'E1 env': dict(fill_env='mod'),
    'E2 envrep': dict(fill_env='replace', p90_cap_db=None),
    # цепстральная огибающая поверх заливки v15 (без ряби)
    'C1 cep90': dict(cep_smooth=90),
    'C2 cep60': dict(cep_smooth=60),
    # ---- v16-шум: верх только в громких кадрах, чувствительный детектор
    'N1 hg28': dict(hi_gate_db=-28.0, hi_split_hz=400.0),
    'N2 hg35': dict(hi_gate_db=-35.0, hi_split_hz=400.0),
    'N3 t12hg28': dict(thr=12.0, hi_gate_db=-28.0, hi_split_hz=400.0),
    'N4 c26hg28': dict(p90_cap_db=26.0, hi_gate_db=-28.0,
                       hi_split_hz=400.0),
    'N5 c24hg28': dict(p90_cap_db=24.0, hi_gate_db=-28.0,
                       hi_split_hz=400.0),
    'N6 c26hg28t128': dict(p90_cap_db=26.0, hi_gate_db=-28.0,
                           hi_split_hz=400.0, tmask=128),
    # адаптивный кап: +26 только в громких кадрах (формантные пики)
    'N7 c26L': dict(p90_cap_loud_db=26.0),
    'N8 c26Lhg28': dict(p90_cap_loud_db=26.0, hi_gate_db=-28.0,
                        hi_split_hz=400.0),
    'N9 c30Lhg28': dict(p90_cap_loud_db=30.0, hi_gate_db=-28.0,
                        hi_split_hz=400.0),
    # длинное окно против «застрявших» формантных провалов в гласных
    'N10 t256': dict(tmask=256, p90_cap_loud_db=26.0, hi_gate_db=-28.0,
                     hi_split_hz=400.0),
    'N11 t400': dict(tmask=400, p90_cap_loud_db=26.0, hi_gate_db=-28.0,
                     hi_split_hz=400.0),
    # N8 + выходной тilt: голос вперёд относительно баса
    'N12 tilt3': dict(p90_cap_loud_db=26.0, hi_gate_db=-28.0,
                      hi_split_hz=400.0, out_tilt_db=3.0),
    'N13 tilt5': dict(p90_cap_loud_db=26.0, hi_gate_db=-28.0,
                      hi_split_hz=400.0, out_tilt_db=5.0),
    # ---- доминирующие гармоники: кап громкого кадра от p99(tmax)
    'D1 p99+6': dict(cap_loud_p99_db=6.0),
    'D2 p99+6hg28': dict(cap_loud_p99_db=6.0, hi_gate_db=-28.0,
                         hi_split_hz=400.0),
    'D3 p99+0': dict(cap_loud_p99_db=0.0),
    # форма от tmax, громкость от текущего кадра
    'D4 lvl': dict(cap_loud_p99_db=6.0, lvl_adapt=True),
    'D5 lvlhg28': dict(cap_loud_p99_db=6.0, lvl_adapt=True,
                       hi_gate_db=-28.0, hi_split_hz=400.0),
    # частичная адаптация уровня (между D1 и D4)
    'D6 g035': dict(cap_loud_p99_db=6.0, lvl_adapt=True, lvl_gamma=0.35),
    'D7 g06': dict(cap_loud_p99_db=6.0, lvl_adapt=True, lvl_gamma=0.6),
    # без гармонической маски: не врёт ли неверный f0 по пикам
    'D8 nohg': dict(cap_loud_p99_db=6.0, no_hg=True),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default=None)
    ap.add_argument('--case', default=None, help='запустить один конфиг по имени')
    ap.add_argument('--refs', action='store_true',
                    help='метрики original/damaged для сравнения')
    args = ap.parse_args()

    c = ctx()
    if args.refs:
        ref = c['ref16']
        dam16 = librosa.resample(c['y'], orig_sr=SR, target_sr=16000)
        for name, a16 in (('original (эталон)', ref), ('damaged', dam16)):
            n = min(len(a16), len(ref))
            s = float(stoi(ref[:n], a16[:n], 16000, extended=False))
            e = float(stoi(ref[:n], a16[:n], 16000, extended=True))
            pdb, warble = perceptual(a16, ref, c['quiet_ref'])
            print(fmt(dict(stoi=s, estoi=e, logmel=float('nan'),
                           pause_db=pdb, warble=warble,
                           voiced=float('nan')), name))
    names = list(CASES)
    if args.only:
        names = [n for n in names if args.only in n]
    if args.case:
        names = [args.case]

    rows = []
    for n in names:
        cfg = dict(BASE, **CASES[n])
        t = time.time()
        try:
            r = score(cfg)
        except Exception as ex:
            log(f'{n}: ОШИБКА {ex}')
            continue
        rows.append((n, r))
        log(fmt(r, n) + f'  ({time.time() - t:.1f}s)')

    if rows:
        print('\nСортировка по STOI:')
        for n, r in sorted(rows, key=lambda x: -x[1]['stoi']):
            print('  ' + fmt(r, n))


if __name__ == '__main__':
    main()
