#!/usr/bin/env python3
"""Полоса, спад, gate_db и форма гребня при фиксированных лучших tmask/win/thr."""
import itertools
import time

from optimize import score

BASE = dict(thr=20., tmask=56, win=41, harm_width=0.05)
t0 = time.time()
rows = []

for lo, hi, taper, gate in itertools.product(
        (80., 150., 250.),
        (4000., 6000., 8000., 12000.),
        (0.5, 1.0, 2.0),
        (-40., -60., -80.)):
    s, e, _ = score(band=(lo, hi), taper=taper, gate_db=gate, **BASE)
    rows.append((s, e, lo, hi, taper, gate))
    print(f'lo{lo:5.0f} hi{hi:6.0f} taper{taper:4.1f} gate{gate:4.0f} '
          f'STOI {s:.4f} ESTOI {e:.4f}', flush=True)

print('\nТОП-15 по STOI:')
for s, e, lo, hi, taper, gate in sorted(rows, reverse=True)[:15]:
    print(f'  STOI {s:.4f} ESTOI {e:.4f}  lo {lo:5.0f} hi {hi:6.0f} '
          f'taper {taper:4.1f} gate {gate:4.0f}')
print('\nТОП-10 по ESTOI:')
for s, e, lo, hi, taper, gate in sorted(rows, key=lambda r: -r[1])[:10]:
    print(f'  STOI {s:.4f} ESTOI {e:.4f}  lo {lo:5.0f} hi {hi:6.0f} '
          f'taper {taper:4.1f} gate {gate:4.0f}')
print(f'\n{len(rows)} конфигураций за {time.time()-t0:.0f} с')
