#!/usr/bin/env python3
"""
evaluate.py — объективная оценка разборчивости восстановленной речи.

Эталон — original_voice.mp3 (только для измерения, в алгоритме не используется).

Метрики:
  STOI   — коротковременная объективная разборчивость, 0..1 (главная)
  ESTOI  — расширенная STOI, устойчивее к реверберации/нелинейностям
  logmel — RMSE по log-mel спектрограмме, дБ (спектральная близость)
  corr   — корреляция log-mel (спектральная близость)
  SNR    — отношение энергии эталона к энергии ошибки после выравнивания усиления

Использование:
  python evaluate.py --ref original_voice.mp3 damaged_voice.wav restored_voice_v*.wav
  python evaluate.py --ref original_voice.mp3 --glob "out/*.wav" --csv metrics.csv
"""

import argparse
import glob
import os
import sys

import numpy as np
import librosa

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

try:
    from pystoi import stoi as _stoi
    HAVE_STOI = True
except ImportError:  # pragma: no cover
    HAVE_STOI = False

SR = 16000          # частота для STOI
N_FFT = 512
HOP = 128
N_MELS = 80


def load(path, sr=SR):
    y, _ = librosa.load(path, sr=sr, mono=True)
    return y


def align(a, b):
    """Обрезает до общей длины и выравнивает усиление."""
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    denom = np.sum(b * b) + 1e-12
    alpha = np.sum(a * b) / denom
    return a, b * alpha


def metrics(ref, test):
    ref, test = align(ref, test)
    out = {}

    if HAVE_STOI:
        try:
            out['stoi'] = _stoi(ref, test, SR, extended=False)
            out['estoi'] = _stoi(ref, test, SR, extended=True)
        except Exception:
            out['stoi'] = out['estoi'] = float('nan')
    else:
        out['stoi'] = out['estoi'] = float('nan')

    M_ref = librosa.feature.melspectrogram(y=ref, sr=SR, n_fft=N_FFT,
                                           hop_length=HOP, n_mels=N_MELS)
    M_test = librosa.feature.melspectrogram(y=test, sr=SR, n_fft=N_FFT,
                                            hop_length=HOP, n_mels=N_MELS)
    L_ref = librosa.power_to_db(M_ref + 1e-10)
    L_test = librosa.power_to_db(M_test + 1e-10)
    out['logmel'] = float(np.sqrt(np.mean((L_ref - L_test) ** 2)))
    out['corr'] = float(np.corrcoef(L_ref.ravel(), L_test.ravel())[0, 1])

    err = ref - test
    out['snr'] = float(10 * np.log10((np.sum(ref ** 2) + 1e-12) /
                                     (np.sum(err ** 2) + 1e-12)))
    out['dur'] = len(ref) / SR
    return out


def fmt(v, nd=3):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return '   —  '
    return f'{v:.{nd}f}'


def main():
    ap = argparse.ArgumentParser(description='Оценка разборчивости относительно эталона')
    ap.add_argument('files', nargs='*', help='файлы для оценки')
    ap.add_argument('--ref', default='original_voice.mp3', help='эталон')
    ap.add_argument('--glob', default=None, help='маска файлов, напр. "out/*.wav"')
    ap.add_argument('--csv', default=None, help='сохранить таблицу в CSV')
    ap.add_argument('--sort', default='stoi', choices=['stoi', 'logmel', 'corr', 'name'])
    args = ap.parse_args()

    files = list(args.files)
    if args.glob:
        files += sorted(glob.glob(args.glob))
    files = [f for f in dict.fromkeys(files) if os.path.exists(f)]
    if not files:
        print('[!] Нет файлов для оценки.')
        return 1

    if not os.path.exists(args.ref):
        print(f'[!] Эталон не найден: {args.ref}')
        return 1

    if not HAVE_STOI:
        print('[!] pystoi не установлен: pip install pystoi — STOI будет пустым.\n')

    print(f'[*] Эталон: {args.ref}')
    ref = load(args.ref)
    print(f'    {len(ref) / SR:.2f} c, {SR} Гц\n')

    rows = []
    for f in files:
        try:
            y = load(f)
        except Exception as e:
            print(f'[!] {f}: {e}')
            continue
        m = metrics(ref, y)
        m['name'] = os.path.basename(f)
        rows.append(m)

    if args.sort == 'name':
        rows.sort(key=lambda r: r['name'])
    elif args.sort == 'logmel':
        rows.sort(key=lambda r: r['logmel'])
    elif args.sort == 'corr':
        rows.sort(key=lambda r: -r['corr'])
    else:
        rows.sort(key=lambda r: -r['stoi'])

    hdr = f"{'Файл':<28} {'STOI':>6} {'ESTOI':>6} {'logmel':>8} {'corr':>6} {'SNR':>7} {'длит':>6}"
    print(hdr)
    print('-' * len(hdr))
    for r in rows:
        print(f"{r['name']:<28} {fmt(r['stoi']):>6} {fmt(r['estoi']):>6} "
              f"{fmt(r['logmel'], 2):>8} {fmt(r['corr']):>6} "
              f"{fmt(r['snr'], 2):>7} {r['dur']:>6.2f}")

    if args.csv:
        import csv
        with open(args.csv, 'w', newline='', encoding='utf-8') as fh:
            w = csv.writer(fh)
            w.writerow(['file', 'stoi', 'estoi', 'logmel_rmse_db', 'corr', 'snr_db', 'dur'])
            for r in rows:
                w.writerow([r['name'], r['stoi'], r['estoi'], r['logmel'],
                            r['corr'], r['snr'], r['dur']])
        print(f'\n[ok] CSV: {args.csv}')

    return 0


if __name__ == '__main__':
    sys.exit(main())
