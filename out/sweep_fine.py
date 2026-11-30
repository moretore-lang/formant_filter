#!/usr/bin/env python3
"""Тонкий перебор вокруг лучшей области: hw <= 0.15, thr 14..20, tmask 20..40."""
import itertools
import time

from optimize import score

t0 = time.time()
rows = []

for thr, hw, tm in itertools.product(
        (14., 16., 18., 20.),
        (0.05, 0.075, 0.10, 0.125, 0.15),
        (20, 24, 28, 32, 40)):
    s, e, _ = score(thr=thr, tmask=tm, harm_width=hw)
    rows.append((s, e, thr, hw, tm))

print('ТОП-20 по STOI:')
for s, e, thr, hw, tm in sorted(rows, reverse=True)[:20]:
    print(f'  STOI {s:.4f} ESTOI {e:.4f}  thr {thr:4.0f} hw {hw:5.3f} tmask {tm:3d}')
print('\nТОП-10 по ESTOI:')
for s, e, thr, hw, tm in sorted(rows, key=lambda r: -r[1])[:10]:
    print(f'  STOI {s:.4f} ESTOI {e:.4f}  thr {thr:4.0f} hw {hw:5.3f} tmask {tm:3d}')
print(f'\n{len(rows)} конфигураций за {time.time()-t0:.0f} с')
