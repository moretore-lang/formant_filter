#!/usr/bin/env python3
"""Перебор thr / harm_width / tmask / win по STOI."""
import itertools
import time

from optimize import score

t0 = time.time()
rows = []

for thr, hw, tm in itertools.product(
        (12., 16., 20., 24., 28.),
        (0.10, 0.15, 0.20, 0.25, 0.35),
        (12, 24)):
    s, e, st = score(thr=thr, tmask=tm, harm_width=hw)
    rows.append((s, e, thr, hw, tm))
    print(f'thr {thr:4.0f}  hw {hw:4.2f}  tmask {tm:3d}  '
          f'STOI {s:.4f}  ESTOI {e:.4f}')

print('\nТОП-15:')
for s, e, thr, hw, tm in sorted(rows, reverse=True)[:15]:
    print(f'  STOI {s:.4f} ESTOI {e:.4f}  thr {thr:4.0f} hw {hw:4.2f} tmask {tm:3d}')
print(f'\n{len(rows)} конфигураций за {time.time()-t0:.0f} с')
