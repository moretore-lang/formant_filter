import sys
sys.path.insert(0, '.')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import restore as R
from evaluate import load, metrics

ref = load('original_voice.mp3')
for w in (0.25, 0.35, 0.45, 0.6):
    R.restore('damaged_voice.wav', f'out/hw_{w}.wav', method='tmax_harm',
              harm_width=w, verbose=False)
    m = metrics(ref, load(f'out/hw_{w}.wav'))
    print(f'harm_width {w:<5} STOI {m["stoi"]:.3f}  ESTOI {m["estoi"]:.3f}  logmel {m["logmel"]:.2f}')
