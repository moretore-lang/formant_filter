#!/usr/bin/env python3
"""Сборка wav для прослушивания: эталоны + кандидаты v16."""
import os
import shutil
import sys
import importlib.util as iu

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

spec = iu.spec_from_file_location('h', os.path.join(ROOT, 'out',
                                                     'harness_v15.py'))
h = iu.module_from_spec(spec)
spec.loader.exec_module(h)

import soundfile as sf  # noqa: E402

OUT = 'out/listen/актуальные'
os.makedirs(OUT, exist_ok=True)
shutil.copy('original_voice.mp3', f'{OUT}/0_original.mp3')
shutil.copy('damaged_voice.wav', f'{OUT}/0_damaged.wav')

CASES = {
    '1_v15': dict(),
    '2_S16': dict(tmask=16),
    '3_S32': dict(tmask=32),
    '4_S64': dict(tmask=64),
    '5_C1cep90': dict(cep_smooth=90),
}
for name, ov in CASES.items():
    cfg = dict(h.BASE, **ov)
    a, info = h.build(cfg)
    path = f'{OUT}/{name}.wav'
    sf.write(path, a, h.SR)
    print(f'[ok] {path}  filled={info["filled"]:.3f}', flush=True)
print(f'готово: {OUT}/')
