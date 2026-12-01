#!/usr/bin/env python3
"""Сверка restore.py (v15) с стендом: одинаковый конфиг → одинаковый wav."""
import os
import sys

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import harness_v15 as H

CASE = 'p90s+20 hw0.25 g45 q30t64'
cfg = dict(H.BASE, **H.CASES[CASE])
r = H.score(cfg, keep_audio=True)
a = r['audio']
os.makedirs(os.path.join(HERE, 'regen'), exist_ok=True)
sf.write(os.path.join(HERE, 'regen', 'v15_harness.wav'), a, H.SR)
print('harness:', {k: round(float(v), 4) for k, v in r.items()
                   if k != 'audio'})

y, sr, _ = H.R.restore(os.path.join(ROOT, 'damaged_voice.wav'),
                       os.path.join(HERE, 'regen', 'v15_restore.wav'),
                       verbose=False)
n = min(len(a), len(y))
d = np.abs(a[:n] - y[:n])
print(f'maxdiff {d.max():.3e}  rmsdiff {np.sqrt((d ** 2).mean()):.3e}  '
      f'lens {len(a)} vs {len(y)}')
