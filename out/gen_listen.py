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
    '6_N1hg28': dict(hi_gate_db=-28.0, hi_split_hz=400.0),
    '7_N2hg35': dict(hi_gate_db=-35.0, hi_split_hz=400.0),
    '8_N7c26L': dict(p90_cap_loud_db=26.0),
    '9_N8c26Lhg28': dict(p90_cap_loud_db=26.0, hi_gate_db=-28.0,
                         hi_split_hz=400.0),
    '10_N12tilt3': dict(p90_cap_loud_db=26.0, hi_gate_db=-28.0,
                        hi_split_hz=400.0, out_tilt_db=3.0),
    '11_N13tilt5': dict(p90_cap_loud_db=26.0, hi_gate_db=-28.0,
                        hi_split_hz=400.0, out_tilt_db=5.0),
    # круг «доминирующие гармоники»
    '12_D1p99': dict(cap_loud_p99_db=6.0),
    '13_D2p99hg28': dict(cap_loud_p99_db=6.0, hi_gate_db=-28.0,
                         hi_split_hz=400.0),
    '14_D4lvl': dict(cap_loud_p99_db=6.0, lvl_adapt=True),
    '15_D5lvlhg28': dict(cap_loud_p99_db=6.0, lvl_adapt=True,
                         hi_gate_db=-28.0, hi_split_hz=400.0),
    '16_D6g035': dict(cap_loud_p99_db=6.0, lvl_adapt=True,
                      lvl_gamma=0.35),
    '17_D7g06': dict(cap_loud_p99_db=6.0, lvl_adapt=True,
                     lvl_gamma=0.6),
}
for name, ov in CASES.items():
    cfg = dict(h.BASE, **ov)
    a, info = h.build(cfg)
    path = f'{OUT}/{name}.wav'
    sf.write(path, a, h.SR)
    print(f'[ok] {path}  filled={info["filled"]:.3f}', flush=True)
print(f'готово: {OUT}/')
