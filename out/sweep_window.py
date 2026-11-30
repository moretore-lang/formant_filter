#!/usr/bin/env python3
"""Временное окно и окно детектора: tmask 32..96, win 21..51."""
import itertools
import time

from optimize import score

t0 = time.time()
rows = []
for thr, hw, tm, win in itertools.product(
        (18., 20.),
        (0.05, 0.10),
        (32, 40, 48, 56, 64, 80),
        (21, 31, 41, 51)):
    s, e, _ = score(thr=thr, tmask=tm, harm_width=hw, win=win)
    rows.append((s, e, thr, hw, tm, win))
    print(f'thr{thr:4.0f} hw{hw:4.2f} tmask{tm:3d} win{win:3d} '
          f'STOI {s:.4f} ESTOI {e:.4f}', flush=True)

print('\nТОП-15:')
for s, e, thr, hw, tm, win in sorted(rows, reverse=True)[:15]:
    print(f'  STOI {s:.4f} ESTOI {e:.4f}  thr {thr:4.0f} hw {hw:4.2f} '
          f'tmask {tm:3d} win {win:3d}')
print(f'\n{len(rows)} конфигураций за {time.time()-t0:.0f} с')
