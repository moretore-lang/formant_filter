#!/usr/bin/env python3
"""
restore.py — восстановление речи, повреждённой spectral_shredder.py.

Метод: восстановление провалов по времени с сохранением родной фазы.

Почему так, а не как в v4-v11:
  * шинковщик только ослабляет отдельные бины (комб из провалов ~-60 дБ),
    фазу он не меняет -> она цела, Griffin-Lim не нужен и только вредит;
  * маска не провала одинакова от кадра к кадру, поэтому на той же частоте
    почти всегда есть соседние кадры, где бин цел. Локальный максимум по
    времени возвращает энергию, не выдумывая спектр с нуля;
  * STOI меряет временные огибающие полос — именно их и восстанавливает
    временной максимум.

Метрики (STOI/ESTOI относительно original_voice.mp3):
    damaged 0.306 / 0.232  ->  v14 0.523 / 0.330  ->  v15 0.452 / 0.375
    v15: паузы -31.9 дБ (эталон -32.9, v14 был -12.3), warble 19.0
    (эталон 22.3), log-mel 13.1 (v14 15.9), corr 0.779 (v14 0.668).
    Лучшие старые версии (v4-v11): <= 0.306 / 0.232.

Использование:
  python restore.py damaged_voice.wav restored_voice_v15.wav
  python restore.py damaged_voice.wav out/test.wav --thr 20 --tmask 100 --plot
"""

import argparse
import os
import sys

import numpy as np
import librosa
import soundfile as sf
from scipy.ndimage import maximum_filter1d, gaussian_filter1d
from scipy.signal import get_window

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

EPS = 1e-12


# ----------------------------------------------------------------------
# Детектор провалов
# ----------------------------------------------------------------------

def detect_notches(mag_db, win=31, thr=20.0):
    """
    Провал = бин, который глубже локального максимума по частоте на thr дБ.

    Локальный максимум берётся в окне win бинов: уцелевшие соседние
    гармоники восстанавливают огибающую даже сквозь вырез.
    """
    local_max = maximum_filter1d(mag_db, size=win, axis=0, mode='nearest')
    return mag_db < (local_max - thr), local_max


# ----------------------------------------------------------------------
# Заполнение провалов
# ----------------------------------------------------------------------

def harmonic_gate(f0, nb, nt, sr, n_fft, width_frac=0.45):
    """
    Вес 1 на центрах гармоник, спад к середине между ними.

    Нужен, чтобы добавленная временным максимумом энергия ложилась на
    гармоническую сетку F0, а не на фиксированные частоты (иначе добавленные
    пики негармоничны и дают металлический призвук).
    """
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2 * (nb - 1))
    G = np.ones((nb, nt), dtype=np.float32)
    for t in range(nt):
        f0t = f0[t] if t < len(f0) else np.nan
        if not np.isfinite(f0t) or f0t < 55.0:
            continue  # невокализованный кадр: не трогаем
        gap = np.abs(freqs - np.round(freqs / f0t) * f0t)
        G[:, t] = np.exp(-(gap / (width_frac * f0t)) ** 2)
    return G


def frame_envelopes(y, sr, n_fft, hop_length, order=24):
    """LPC-огибающая каждого кадра STFT (center=True), линейная, nb×nt.

    All-pole прогноз САМОГО кадра по его сигналу: модель проходит сквозь
    узкие провалы (формантный пик сидит «в плечах») и возвращает форму
    форманта без временно́го заимствования — переходы и буквы не смазываются.
    Масштаб (уровень кадра) задаётся уцелевшими бинами при заливке.
    """
    nb = n_fft // 2 + 1
    pad = np.pad(y, n_fft // 2)
    nt = len(y) // hop_length + 1
    win = get_window('hann', n_fft, fftbins=True)
    z = np.exp(-1j * np.linspace(0.0, np.pi, nb))
    env = np.empty((nb, nt))
    for t in range(nt):
        seg = pad[t * hop_length:t * hop_length + n_fft] * win
        if np.max(np.abs(seg)) < 1e-10:
            env[:, t] = 0.0
            continue
        a = librosa.lpc(seg, order=order)
        env[:, t] = 1.0 / (np.abs(np.polyval(a, z)) + EPS)
    return env


def fill_temporal_max(mag, notch, tmask=24, band=(150.0, 8000.0),
                      band_taper_oct=1.0, sr=44100, gate_db=-60.0,
                      harm_gate=None,
                      qmask_gate_db=None, qmask_tmask=64,
                      p90_cap_db=None, p90_pct=90, taper_hi=2.0,
                      env=None, env_mode='replace', cep_smooth=None,
                      hi_gate_db=None, hi_split_hz=None,
                      p90_cap_loud_db=None, p90_loud_gate_db=-25.0,
                      cap_loud_p99_db=None, lvl_adapt=False,
                      lvl_gamma=1.0):
    """
    Провал заполняется локальным максимумом по времени.

    tmask          — полуокно по времени, кадров (±tmask)
    band           — полоса, где восстановление имеет смысл; выше ~9 кГц
                     разборчивости нет, там лучше не трогать вообще
    band_taper_oct — плавный спад усиления за границами полосы, октав.
                     Без него на границе полосы слышна ступенька.
    gate_db        — кадры тише (max - |gate_db|) дБ не трогаем
    qmask_gate_db  — кадры тише (max + qmask_gate_db) дБ заимствуют
                     коротким окном ±qmask_tmask (не тянут речь из
                     далёких громких кадров → паузы не шумят)
    p90_cap_db     — потолок заливки: водяной знак кадра (p90-й
                     перцентиль УЦЕЛЕВШИХ бинов) + маржа p90_cap_db, дБ
    taper_hi       — второй (поверх band_taper_oct) спад у верхней
                     границы полосы, октав
    env            — LPC-огибающая кадров (frame_envelopes); если задана,
                     провалы заполняются формантным прогнозом самого кадра
    env_mode       — 'mod': tmax × env/env_tmax (уровень от tmax, структура
                     от огибающей); 'replace'/'max' — режимы с якорем
    cep_smooth     — если задан (квифренция, семплы), содержимое провалов
                     ПОСЛЕ заливки заменяется цепстральной огибающей
                     (снимает частотную рябь временно́го заимствования,
                     уровень берётся у соседних уцелевших бинов)
    hi_gate_db     — вместе с hi_split_hz: бины ВЫШЕ split_hz заливаются
                     только в кадрах тише (max + hi_gate_db) дБ — паузы и
                     мягкая речь не получают верхний шум заимствованием
    hi_split_hz    — граница (Гц) верхней зоны hi_gate (обычно 400)
    p90_cap_loud_db — маржа капа для ГРОМКИХ кадров (frame_db ≥
                     max + p90_loud_gate_db): p90 уцелевших в громком
                     кадре занижен (шилковщик съедает пики) — без
                     запаса срезаются формантные пики
    cap_loud_p99_db — для громких кадров потолок поднимается до
                     p99(tmax)+эта маржа: доминирующие гармоники (топ-5
                     пиков кадра) восстанавливаются до уровня tmax,
                     а не срезаются водяным знаком уцелевших долин
    lvl_adapt      — True: tmax масштабируется на уровень ТЕКУЩЕГО кадра
                     отнаительно окна (L[t]/max_L): форма гребня — от
                     временно́го максимума, громкость — мгновенная.
                     Убирает «не тот громкостьный момент» на пиках и
                     дополнительно гасит заливку в тихих кадрах
    """
    out = mag.copy()
    nb, nt = mag.shape

    freqs = librosa.fft_frequencies(sr=sr, n_fft=2 * (nb - 1))
    lo, hi = band
    lo_safe = np.maximum(freqs, 1.0)
    w = np.minimum(
        np.clip(1.0 - np.log2(lo_safe / hi) / band_taper_oct, 0.0, 1.0),
        np.clip(np.log2(lo_safe / lo) / band_taper_oct, 0.0, 1.0),
    )
    w = np.where(freqs > hi * 2 ** band_taper_oct, 0.0, w)
    w = np.where(freqs < lo / 2 ** band_taper_oct, 0.0, w)
    if taper_hi > 0:
        w = w * np.clip(1.0 - np.log2(np.maximum(freqs, 1.0) / hi)
                        / taper_hi, 0.0, 1.0)
    else:
        w = w * (freqs <= hi)

    sel = notch & (w[:, None] > 0)
    frame_db = 20.0 * np.log10(np.mean(mag, axis=0) + EPS)
    sel[:, frame_db < frame_db.max() + gate_db] = False
    if hi_gate_db is not None and hi_split_hz is not None:
        hi = freqs >= hi_split_hz
        bad = frame_db < frame_db.max() + hi_gate_db
        sel[hi[:, None] & bad[None, :]] = False

    if not sel.any():
        return out, {'bins': 0, 'frac': 0.0, 'median_gain_db': 0.0,
                     'p95_gain_db': 0.0}

    tmax = maximum_filter1d(mag, size=2 * tmask + 1, axis=1, mode='nearest')

    # Тихие кадры: короткое окно заимствования, чтобы не тянуть энергию
    # речи из далёких громких кадров (шум в паузах).
    if qmask_gate_db is not None:
        tmax_q = maximum_filter1d(mag, size=2 * qmask_tmask + 1, axis=1,
                                  mode='nearest')
        quiet_cols = frame_db < (frame_db.max() + qmask_gate_db)
        tmax[:, quiet_cols] = tmax_q[:, quiet_cols]

    if lvl_adapt:
        # громкость текущего кадра относительно максимума окна: форма —
        # от tmax, уровень — мгновенный (доминирующие гармоники не берут
        # громкость чужого момента). lvl_gamma < 1 — частичная адаптация.
        lvl_w = maximum_filter1d(frame_db, size=2 * tmask + 1,
                                 mode='nearest')
        tmax = tmax * (10.0 ** (lvl_gamma * (frame_db - lvl_w) / 20.0))[
            None, :]

    # Формантный прогноз самого кадра. Сырая огибающая — без уровня
    # (a[0]=1), якорим по p90 спектра КАДРА (не по уцелевшим: шинковщик
    # съедает пики, уцелевшие не знают высоты съеденного).
    if env is not None:
        Db = 20.0 * np.log10(mag + EPS)
        edb = 20.0 * np.log10(env + EPS)
        off = np.percentile(Db, 90, axis=0) - np.percentile(edb, 90, axis=0)
        env_s = env * 10.0 ** (off[None, :] / 20.0)
        if env_mode == 'mod':
            # Уровень от tmax (откалиброван), модуляция структуры — от
            # огибающей кадра: tmax × env/env_tmax ≤ tmax.
            env_t = maximum_filter1d(env_s, size=2 * tmask + 1, axis=1,
                                     mode='nearest')
            tmax = tmax * (env_s / (env_t + EPS))
        elif env_mode == 'max':
            tmax = np.maximum(tmax, env_s)
        else:
            tmax = env_s

    # Потолок по «водяному знаку» кадра: 90-й перцентиль уровня УЦЕЛЕВШИХ
    # бинов кадра (+ маржа). В речи p90 ≈ пики гармоник (полное
    # восстановление), в паузах p90 ≈ уровень шума (заливка тихая).
    if p90_cap_db is not None:
        frame_p90 = np.empty(nt)
        for t in range(nt):
            m = ~sel[:, t]
            frame_p90[t] = (np.percentile(mag[m, t], p90_pct)
                            if m.sum() >= 10
                            else np.percentile(mag[:, t], p90_pct))
        margin = np.full(nt, float(p90_cap_db))
        loud = frame_db >= frame_db.max() + p90_loud_gate_db
        if p90_cap_loud_db is not None:
            margin[loud] = float(p90_cap_loud_db)
        frame_p90 = frame_p90 * (10.0 ** (margin / 20.0))
        if cap_loud_p99_db is not None:
            cap_hi = (np.percentile(tmax, 99, axis=0)
                      * 10.0 ** (cap_loud_p99_db / 20.0))
            frame_p90 = np.where(loud, np.maximum(frame_p90, cap_hi),
                                 frame_p90)
        tmax = np.minimum(tmax, frame_p90[None, :])

    gain = np.maximum(1.0, tmax / (mag + EPS))

    # усиление плавно гасится к границам полосы
    gain_soft = 1.0 + w[:, None] * (gain - 1.0)
    if harm_gate is not None:
        gain_soft = 1.0 + (gain_soft - 1.0) * harm_gate
    out[sel] = mag[sel] * gain_soft[sel]

    if cep_smooth:
        # Цепстральная огибающая залитого спектра: в провалах оставляем
        # гладкую форму (уровень — у соседних бинов), рябь временно́го
        # заимствования уходит. Квифренция > периода F0 (<400 Гц) и
        # < периода формы (~500 Гц и выше) — форма остаётся, комб — нет.
        nfft = 2 * (nb - 1)
        c = np.fft.irfft(np.log(out + EPS), n=nfft, axis=0)
        q = int(cep_smooth)
        c[q + 1:nfft - q] = 0.0
        envc = np.exp(np.fft.rfft(c, n=nfft, axis=0)[:nb].real)
        out[sel] = envc[sel]

    g_db = 20 * np.log10(gain[sel] + EPS)
    stats = {
        'bins': int(sel.sum()),
        'frac': float(sel.mean()),
        'median_gain_db': float(np.median(g_db)),
        'p95_gain_db': float(np.percentile(g_db, 95)),
    }
    return out, stats


def band_weight(freqs, band, taper_oct):
    """Вес 1 внутри полосы с плавным спадом taper_oct октав по краям."""
    lo, hi = band
    lo_safe = np.maximum(freqs, 1.0)
    w = np.minimum(
        np.clip(1.0 - np.log2(lo_safe / hi) / taper_oct, 0.0, 1.0),
        np.clip(np.log2(lo_safe / lo) / taper_oct, 0.0, 1.0),
    )
    w = np.where(freqs > hi * 2 ** taper_oct, 0.0, w)
    w = np.where(freqs < lo / 2 ** taper_oct, 0.0, w)
    return w


def estimate_f0(y, sr, hop_length, n_fft, fmin=60.0, fmax=400.0):
    """
    F0 по НИЗКОЙ полосе: она почти не повреждена шинковщиком.
    Возвращает массив F0 в кадрах STFT (NaN на невокализованных).
    """
    from scipy.signal import butter, sosfiltfilt

    nyq = sr / 2.0
    sos = butter(4, min(1500.0, 0.9 * nyq) / nyq, btype='low', output='sos')
    y_low = sosfiltfilt(sos, y)

    f0, voiced, _ = librosa.pyin(
        y_low, fmin=fmin, fmax=fmax, sr=sr,
        frame_length=2 * n_fft, hop_length=hop_length,
    )
    f0 = np.asarray(f0, dtype=float)
    return f0


def fill_harmonic(mag, notch, f0, sr, n_fft,
                  band=(150.0, 8000.0), band_taper_oct=1.0,
                  gate_db=-60.0, peak_bins=3, shape_sigma=1.4,
                  fallback_tmask=6):
    """
    Провалы заполняются ГАРМОНИЧЕСКОЙ моделью, привязанной к F0.

    Зачем: максимум по времени берётся на фиксированных частотах, а
    гармоники голоса двигаются вместе с F0. Добавленная энергия оказывается
    негармонической и бьётся с настоящими гармониками — слышен металлический
    "инопланетный" призвук. Здесь добавленные пики всегда кратны текущей F0.

    Амплитуды гармоник берутся из УЦЕЛЕВШИХ бинов того же кадра, недостающие
    интерполируются по номеру гармоники. Фаза — родная, из damaged.
    """
    out = mag.copy()
    nb, nt = mag.shape

    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    w = band_weight(freqs, band, band_taper_oct)

    sel = notch & (w[:, None] > 0)
    frame_db = 20.0 * np.log10(np.mean(mag, axis=0) + EPS)
    sel[:, frame_db < frame_db.max() + gate_db] = False

    if not sel.any():
        return out, {'bins': 0, 'frac': 0.0, 'harmonics': 0,
                     'median_gain_db': 0.0, 'p95_gain_db': 0.0}

    # запасной вариант для невокализованных кадров (фрикативы — это шум)
    tmax_s = maximum_filter1d(mag, size=2 * fallback_tmask + 1, axis=1,
                              mode='nearest')

    f_hi = band[1] * 2 ** band_taper_oct
    offs = np.arange(-peak_bins, peak_bins + 1)
    shape = np.exp(-(offs ** 2) / (2.0 * shape_sigma ** 2))

    n_harm = 0
    gains = []

    for t in range(nt):
        cols = sel[:, t]
        if not cols.any():
            continue

        f0t = f0[t] if t < len(f0) else np.nan
        if not np.isfinite(f0t) or f0t < 55.0:
            cur = mag[cols, t]
            out[cols, t] = np.maximum(cur, tmax_s[cols, t])
            gains.append(20 * np.log10(np.maximum(cur, tmax_s[cols, t]) /
                                       (cur + EPS)))
            continue

        bs = np.arange(1, int(f_hi // f0t) + 1) * f0t
        bs = np.round(bs * n_fft / sr).astype(int)
        bs = bs[(bs > 0) & (bs < nb - 1)]
        if bs.size < 3:
            continue

        # амплитуда каждой гармоники по уцелевшим бинам в её окрестности
        A = np.full(bs.size, np.nan)
        for i, b in enumerate(bs):
            lo = max(0, b - peak_bins)
            hi = min(nb, b + peak_bins + 1)
            ok = ~notch[lo:hi, t]
            if ok.any():
                A[i] = mag[lo:hi, t][ok].max()

        ok = np.isfinite(A)
        if ok.sum() < 2:
            continue

        idx = np.arange(A.size)
        A_fit = np.exp(np.interp(idx, idx[ok], np.log(A[ok] + EPS)))

        # модель: гауссовы пики в центрах гармоник
        model = np.zeros(nb)
        for o, sh in zip(offs, shape):
            pos = bs + o
            good = (pos >= 0) & (pos < nb)
            np.maximum.at(model, pos[good], (A_fit * sh)[good])

        n_harm += bs.size

        cur = mag[:, t]
        fixed = np.maximum(cur, model * w)
        out[cols, t] = fixed[cols]
        gains.append(20 * np.log10(fixed[cols] / (cur[cols] + EPS)))

    g_all = np.concatenate(gains) if gains else np.zeros(1)
    stats = {
        'bins': int(sel.sum()),
        'frac': float(sel.mean()),
        'harmonics': n_harm,
        'median_gain_db': float(np.median(g_all)),
        'p95_gain_db': float(np.percentile(g_all, 95)),
    }
    return out, stats


# ----------------------------------------------------------------------
# Основной конвейер
# ----------------------------------------------------------------------

def restore(input_path, output_path,
            n_fft=704, hop_length=176,
            method='tmax_harm',
            win=28, thr=18.0, tmask=140,
            band=(150.0, 8000.0), band_taper_oct=2.0, harm_width=0.25,
            fmin=75.0,
            gain_sigma_freq=0.0, gain_sigma_time=0.0,
            tilt_db_per_oct=0.0, tilt_from_hz=1000.0,
            gate_db=-45.0,
            qmask_gate_db=-30.0, qmask_tmask=64,
            p90_cap_db=20.0,
            plot=False, verbose=True):
    y, sr = librosa.load(input_path, sr=None, mono=True)
    if y.ndim > 1:
        y = librosa.to_mono(y)

    if verbose:
        print(f'[*] {os.path.basename(input_path)}: {len(y) / sr:.2f} c, {sr} Гц')

    S = librosa.stft(y, n_fft=n_fft, hop_length=hop_length,
                     win_length=n_fft, window='hann', center=True)
    mag = np.abs(S)
    phase = np.angle(S)
    mag_db = 20.0 * np.log10(mag + EPS)

    notch, _ = detect_notches(mag_db, win=win, thr=thr)

    if method in ('harm', 'tmax_harm'):
        f0 = estimate_f0(y, sr, hop_length, n_fft, fmin=fmin)
    else:
        f0 = None

    if method == 'harm':
        mag_new, stats = fill_harmonic(mag, notch, f0, sr, n_fft,
                                       band=band, band_taper_oct=band_taper_oct,
                                       gate_db=gate_db)
    else:
        hg = None
        if method == 'tmax_harm':
            hg = harmonic_gate(f0, mag.shape[0], mag.shape[1], sr, n_fft,
                               width_frac=harm_width)
        mag_new, stats = fill_temporal_max(mag, notch, tmask=tmask, band=band,
                                           band_taper_oct=band_taper_oct,
                                           sr=sr, gate_db=gate_db,
                                           harm_gate=hg,
                                           qmask_gate_db=qmask_gate_db,
                                           qmask_tmask=qmask_tmask,
                                           p90_cap_db=p90_cap_db)

    if verbose:
        extra = f', гармоник: {stats["harmonics"]}' if 'harmonics' in stats else ''
        print(f'    провалов: {100 * notch.mean():.1f}% бинов, '
              f'восстановлено: {100 * stats["frac"]:.1f}%{extra} '
              f'(медианный подъём {stats["median_gain_db"]:.1f} дБ, '
              f'p95 {stats["p95_gain_db"]:.1f} дБ)')

    # Сглаживание применённого усиления (по умолчанию выключено: в замерах
    # оно немного ухудшало STOI, но полезно, если слышен "звон").
    if gain_sigma_freq > 0 or gain_sigma_time > 0:
        gain_db = 20.0 * np.log10((mag_new + EPS) / (mag + EPS))
        if gain_sigma_freq > 0:
            gain_db = gaussian_filter1d(gain_db, sigma=gain_sigma_freq, axis=0,
                                        mode='nearest')
        if gain_sigma_time > 0:
            gain_db = gaussian_filter1d(gain_db, sigma=gain_sigma_time, axis=1,
                                        mode='nearest')
        mag_new = mag * (10.0 ** (gain_db / 20.0))

    # Мягкий подъём ВЧ: на STOI почти не влияет (он инвариантен к усилению
    # полос), но помогает слуху — компенсирует "задавленность" записи.
    if tilt_db_per_oct > 0:
        freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
        octs = np.maximum(0.0, np.log2(np.maximum(freqs, 1.0) / tilt_from_hz))
        mag_new *= (10.0 ** (tilt_db_per_oct * octs / 20.0))[:, None]
        if verbose:
            print(f'    подъём ВЧ: {tilt_db_per_oct:.1f} дБ/окт выше {tilt_from_hz:.0f} Гц')

    y_out = librosa.istft(mag_new * np.exp(1j * phase), hop_length=hop_length,
                          win_length=n_fft, window='hann', center=True,
                          length=len(y))

    peak = np.max(np.abs(y_out))
    if peak > 0:
        y_out = y_out / peak * 0.95

    d = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(d, exist_ok=True)
    sf.write(output_path, y_out, sr)
    if verbose:
        print(f'[ok] {output_path}')

    if plot:
        save_plot(y, y_out, sr, n_fft, hop_length, output_path)

    return y_out, sr, stats


def save_plot(y_in, y_out, sr, n_fft, hop_length, output_path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    for ax, sig, title, cmap in (
        (axes[0], y_in, 'DAMAGED', 'magma'),
        (axes[1], y_out, 'RESTORED', 'viridis'),
    ):
        S = np.abs(librosa.stft(sig, n_fft=n_fft, hop_length=hop_length))
        db = librosa.amplitude_to_db(S, ref=np.max)
        img = librosa.display.specshow(db, sr=sr, hop_length=hop_length,
                                       x_axis='time', y_axis='hz', ax=ax,
                                       cmap=cmap, vmin=-80, vmax=0)
        ax.set_title(title)
        plt.colorbar(img, ax=ax, format='%+2.0f dB')
    plt.tight_layout()
    p = os.path.splitext(output_path)[0] + '_check.png'
    plt.savefig(p, dpi=120)
    plt.close()
    print(f'    график: {p}')


def main():
    ap = argparse.ArgumentParser(
        description='Ремонт провалов повреждённого спектра с сохранением фазы')
    ap.add_argument('input')
    ap.add_argument('output')
    ap.add_argument('--method', choices=['tmax', 'harm', 'tmax_harm'],
                    default='tmax_harm',
                    help='tmax: максимум по времени; harm: гармоническая модель '
                         'по F0; tmax_harm: tmax только на гармониках F0')
    ap.add_argument('--n-fft', type=int, default=704)
    ap.add_argument('--hop-length', type=int, default=176)
    ap.add_argument('--win', type=int, default=28,
                    help='окно поиска локального максимума, бинов')
    ap.add_argument('--thr', type=float, default=18.0,
                    help='порог провала: дБ ниже локального максимума по частоте')
    ap.add_argument('--tmask', type=int, default=140,
                    help='полуокно по времени для восстановления, кадров')
    ap.add_argument('--band-low', type=float, default=150.0)
    ap.add_argument('--band-high', type=float, default=8000.0)
    ap.add_argument('--band-taper', type=float, default=2.0,
                    help='плавный спад на границах полосы, октав')
    ap.add_argument('--harm-width', type=float, default=0.25,
                    help='ширина гармонического гребня в долях F0 (tmax_harm)')
    ap.add_argument('--fmin', type=float, default=75.0,
                    help='нижняя граница поиска F0, Гц')
    ap.add_argument('--sigma-freq', type=float, default=0.0)
    ap.add_argument('--sigma-time', type=float, default=0.0)
    ap.add_argument('--tilt', type=float, default=0.0,
                    help='подъём ВЧ, дБ/окт выше 1 кГц (для слуха, не для STOI)')
    ap.add_argument('--gate-db', type=float, default=-45.0,
                    help='кадры тише (max - |gate|) дБ не трогаем')
    ap.add_argument('--qmask-gate', type=float, default=-30.0,
                    help='тихие кадры (max + qmask) дБ: короткое окно '
                         'заимствования (паузы не шумят); -999 — выкл.')
    ap.add_argument('--qmask-tmask', type=int, default=64,
                    help='полуокно заимствования тихих кадров, кадров')
    ap.add_argument('--p90-cap', type=float, default=20.0,
                    help='потолок заливки: p90 выживших бинов кадра + '
                         'маржа, дБ; 999 — выкл.')
    ap.add_argument('--plot', action='store_true')
    ap.add_argument('--no-verbose', action='store_true')
    args = ap.parse_args()

    if not os.path.exists(args.input):
        raise SystemExit(f'[!] Файл не найден: {args.input}')

    restore(args.input, args.output,
            n_fft=args.n_fft, hop_length=args.hop_length,
            method=args.method,
            win=args.win, thr=args.thr, tmask=args.tmask,
            band=(args.band_low, args.band_high),
            band_taper_oct=args.band_taper, harm_width=args.harm_width,
            fmin=args.fmin,
            gain_sigma_freq=args.sigma_freq, gain_sigma_time=args.sigma_time,
            tilt_db_per_oct=args.tilt, gate_db=args.gate_db,
            qmask_gate_db=args.qmask_gate, qmask_tmask=args.qmask_tmask,
            p90_cap_db=args.p90_cap,
            plot=args.plot, verbose=not args.no_verbose)


if __name__ == '__main__':
    main()
