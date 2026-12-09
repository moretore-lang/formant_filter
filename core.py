"""Общее ядро «Восстановления речи»: конвейер restore.py, метрики,
пресеты серий и рисование. Используется веб-приложением (app.py,
Streamlit) и нативным десктопным (app_qt.py, PySide6).
"""
import functools
import io
import os

import numpy as np
import librosa
import soundfile as sf
from matplotlib.figure import Figure

import restore as R
import spectral_shredder as SH
from evaluate import load as load_ref16
from pystoi import stoi

SR, N_FFT, HOP = 44100, 704, 176
ROOT = os.path.dirname(os.path.abspath(__file__))
REF_PATH = os.path.join(ROOT, "original_voice.mp3")
DEF_PATH = os.path.join(ROOT, "damaged_voice.wav")

# ------------------------------------------------------------- пресеты
# Ключи = имена параметров. Значения по умолчанию — конфигурация v15.
WIDGET_DEFAULTS = {
    "tmask": 140, "thr": 18, "win": 28, "hw": 0.25, "gate": -45,
    "q_on": True, "q_db": -30, "q_t": 64, "cap": 20,
    "hg": False, "hg_db": -28, "hg_split": 400,
    "cl": False, "cl_db": 26,
    "p99": False, "p99_db": 6,
    "lvl": False, "gamma": 0.35,
    "tilt": False, "tilt_db": 3,
    "cep": False, "cep_val": 90,
}

PRESETS = {
    "База v15": {},
    "S16 — окно ±16 кадров": {"tmask": 16},
    "S32 — окно ±32": {"tmask": 32},
    "S64 — окно ±64": {"tmask": 64},
    "C1 — кепстр 90": {"cep": True, "cep_val": 90},
    "N1 — верх ≥400 Гц в громких (−28)": {"hg": True, "hg_db": -28},
    "N2 — верх в громких (−35)": {"hg": True, "hg_db": -35},
    "N7 — кап +26 в громких": {"cl": True, "cl_db": 26},
    "N8 — кап +26 + верх": {"cl": True, "cl_db": 26, "hg": True,
                            "hg_db": -28},
    "N12 — N8 + наклон +3 дБ": {"cl": True, "cl_db": 26, "hg": True,
                                "hg_db": -28, "tilt": True,
                                "tilt_db": 3},
    "N13 — N8 + наклон +5 дБ": {"cl": True, "cl_db": 26, "hg": True,
                                "hg_db": -28, "tilt": True,
                                "tilt_db": 5},
    "D1 — кап P99+6 (главные пики)": {"p99": True, "p99_db": 6},
    "D2 — D1 + верх в громких": {"p99": True, "p99_db": 6, "hg": True,
                                 "hg_db": -28},
    "D6 — D1 + подстройка γ=0.35": {"p99": True, "p99_db": 6,
                                    "lvl": True, "gamma": 0.35},
}


def params_from_preset(name: str) -> dict:
    """Состояние параметров для пресета (полный словарь)."""
    vals = dict(WIDGET_DEFAULTS)
    vals.update(PRESETS[name])
    return vals


# ----------------------------------------------------- режим / порча
def is_damaged_name(path) -> bool:
    """Есть ли 'damaged' в имени файла (регистронезависимо):
    True — запись испорчена, её надо восстанавливать."""
    return "damaged" in os.path.basename(path or "").lower()


def damaged_path_for(clean_path: str) -> str:
    """Путь для испорченной копии: X.* → X_damaged.wav (мы пишем wav)."""
    stem, _ = os.path.splitext(clean_path)
    return stem + "_damaged.wav"


def find_reference(damaged_path: str) -> str:
    """Чистая запись для испорченной: X_damaged.ext → X.ext;
    если пары нет — общий эталон REF_PATH."""
    if damaged_path:
        stem, ext = os.path.splitext(damaged_path)
        low = stem.lower()
        for suf in ("_damaged", "-damaged", " damaged"):
            if low.endswith(suf):
                base = stem[: -len(suf)]
                exts = dict.fromkeys((ext, ".wav", ".mp3",
                                      ".flac", ".ogg"))
                for e in exts:
                    cand = base + e
                    if os.path.isfile(cand):
                        return cand
    return REF_PATH


def damage_bytes(data: bytes, progress=None) -> bytes:
    """Порча чистой записи ТЕМ ЖЕ шреддером, что spectral_shredder.py
    (STFT 512/hop 384, LPC 24, 8 гармоник × 8 формант, −60 дБ, ±5 бинов).
    data — байты чистой записи; возвращает байты wav."""

    def cb(msg):
        if progress:
            progress(msg)

    y, sr = librosa.load(io.BytesIO(data), sr=None, mono=True)
    cb("Шреддер: STFT…")
    S = librosa.stft(y, n_fft=SH.N_FFT, hop_length=SH.HOP_LENGTH,
                     win_length=SH.N_FFT, window="hann")
    mag = np.abs(S).copy()
    phase = np.angle(S)
    frames = librosa.util.frame(y, frame_length=SH.N_FFT,
                                hop_length=SH.HOP_LENGTH)
    gain = 10 ** (SH.GAIN_REDUCTION_DB / 20.0)
    n_frames = min(S.shape[1], frames.shape[1])
    cb(f"Шреддер: LPC, {n_frames} кадров…")
    for i in range(n_frames):
        if progress and i % 900 == 0:
            progress(f"Шреддер: кадр {i} / {n_frames}")
        frame = frames[:, i]
        if np.sum(frame ** 2) < 1e-8:
            continue
        envelope = SH.compute_lpc_envelope(frame, sr, SH.N_FFT,
                                           SH.LPC_ORDER)
        peaks = SH.find_formant_peaks(
            envelope, sr, SH.N_FFT, num_formants=SH.NUM_FORMANTS,
            min_freq=SH.MIN_FORMANT_FREQ, max_freq=SH.MAX_FORMANT_FREQ)
        for fbin in peaks:
            hbins = SH.find_harmonics_in_formant_region(
                mag[:, i], fbin, SH.N_FFT,
                num_harmonics=SH.NUM_HARMONICS,
                neighborhood=SH.BIN_NEIGHBORHOOD)
            for hbin in hbins:
                mag[hbin, i] *= gain
    cb("Шреддер: ISTFT…")
    out = librosa.istft(mag * np.exp(1j * phase),
                        hop_length=SH.HOP_LENGTH,
                        win_length=SH.N_FFT, window="hann",
                        length=len(y))
    pk = np.max(np.abs(out))
    if pk > 0:
        out = out / pk * 0.95
    buf = io.BytesIO()
    sf.write(buf, out, sr, format="WAV")
    return buf.getvalue()


# --------------------------------------------------------------- данные
@functools.lru_cache(maxsize=8)
def bundle(ref=REF_PATH) -> dict:
    """Чистая запись: сигнал, речевые кадры, референс 16 кГц, тихие кадры.
    ref — путь к чистой записи или её байты (загруженный файл)."""
    if isinstance(ref, bytes):
        y, _ = librosa.load(io.BytesIO(ref), sr=None, mono=True)
        ref16 = librosa.load(io.BytesIO(ref), sr=16000, mono=True)[0]
    else:
        y, _ = librosa.load(ref, sr=None, mono=True)
        ref16 = load_ref16(ref)
    y = y / np.max(np.abs(y)) * 0.95
    rms = librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=HOP)[0]
    S = librosa.stft(y, n_fft=N_FFT, hop_length=HOP, win_length=N_FFT,
                     window="hann", center=True)
    mag = np.abs(S)
    m = min(len(rms), mag.shape[1])
    speech = rms[:m] > np.percentile(rms[:m], 15)
    freqs = librosa.fft_frequencies(sr=SR, n_fft=N_FFT)
    rms16 = librosa.feature.rms(y=ref16, hop_length=256)[0]
    quiet16 = rms16 < np.percentile(rms16, 15)
    return dict(y=y, speech=speech, freqs=freqs,
                ref16=ref16, quiet16=quiet16)


@functools.lru_cache(maxsize=16)
def load_audio(data: bytes) -> np.ndarray:
    y, sr = librosa.load(io.BytesIO(data), sr=None, mono=True)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    pk = np.max(np.abs(y))
    return y / pk * 0.95 if pk > 0 else y


@functools.lru_cache(maxsize=16)
def estimate_f0_cached(data: bytes) -> np.ndarray:
    return R.estimate_f0(load_audio(data), SR, HOP, N_FFT, fmin=75.0)


def db_spec(y) -> np.ndarray:
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP,
                            win_length=N_FFT, window="hann",
                            center=True))
    return 20 * np.log10(S + R.EPS)


@functools.lru_cache(maxsize=8)
def perceptual_metrics(restored: bytes, ref=REF_PATH) -> dict:
    """STOI, ESTOI, паузы, warble относительно чистой записи (ref)."""
    b = bundle(ref)
    a16 = librosa.resample(load_audio(restored), orig_sr=SR,
                           target_sr=16000)
    ref16, q = b["ref16"], b["quiet16"]
    n = min(len(a16), len(ref16))
    s = float(stoi(ref16[:n], a16[:n], 16000, extended=False))
    e = float(stoi(ref16[:n], a16[:n], 16000, extended=True))
    a16c, refc, qc = a16[:n], ref16[:n], q[:n]
    rms = librosa.feature.rms(y=a16c, hop_length=256)[0]
    m = min(len(rms), len(qc))
    rms, qc = rms[:m], qc[:m]
    loud = rms[~qc].mean()
    pause = float(20 * np.log10((rms[qc].mean() + 1e-12) /
                                (loud + 1e-12)))
    S = np.abs(librosa.stft(a16c, n_fft=512, hop_length=256))
    mm = min(S.shape[1], len(qc))
    L = 20 * np.log10(S[:, :mm][:, qc[:mm]] + 1e-12)
    fr = librosa.fft_frequencies(sr=16000, n_fft=512)
    L = L[(fr >= 200) & (fr <= 4000)]
    warble = float(np.mean(np.std(L, axis=1)))
    return dict(stoi=s, estoi=e, pause=pause, warble=warble)


# ----------------------------------------------------------- конвейер
def restore_bytes(damaged: bytes, p: dict, progress=None) -> bytes:
    """Полный конвейер restore.py по параметрам p → wav-байты."""

    def cb(msg):
        if progress:
            progress(msg)

    y = load_audio(damaged)
    cb("Спектрограмма…")
    S = librosa.stft(y, n_fft=N_FFT, hop_length=HOP, win_length=N_FFT,
                     window="hann", center=True)
    mag, phase = np.abs(S), np.exp(1j * np.angle(S))
    mag_db = 20 * np.log10(mag + R.EPS)
    nb, nt = mag.shape

    cb("Детектор дыр…")
    notch = R.detect_notches(mag_db, win=int(p["win"]),
                             thr=float(p["thr"]))[0]
    cb("Оценка f0 (может занять ~30 с)…")
    hg = R.harmonic_gate(estimate_f0_cached(damaged), nb, nt, SR, N_FFT,
                         width_frac=float(p["hw"]))

    cb("Заливка и ограничитель…")
    mn, _ = R.fill_temporal_max(
        mag, notch,
        tmask=int(p["tmask"]), band=(150.0, 8000.0),
        band_taper_oct=2.0, sr=SR, gate_db=float(p["gate"]),
        harm_gate=hg,
        qmask_gate_db=float(p["q_db"]) if p["q_on"] else None,
        qmask_tmask=int(p["q_t"]),
        p90_cap_db=float(p["cap"]), taper_hi=2.0,
        cep_smooth=int(p["cep_val"]) if p["cep"] else None,
        hi_gate_db=float(p["hg_db"]) if p["hg"] else None,
        hi_split_hz=float(p["hg_split"]) if p["hg"] else None,
        p90_cap_loud_db=float(p["cl_db"]) if p["cl"] else None,
        cap_loud_p99_db=float(p["p99_db"]) if p["p99"] else None,
        lvl_adapt=bool(p["lvl"]), lvl_gamma=float(p["gamma"]))

    cb("ISTFT…")
    a = librosa.istft(mn * phase, hop_length=HOP, win_length=N_FFT,
                      window="hann", center=True, length=len(y))
    if p["tilt"]:
        St = librosa.stft(a, n_fft=1024, hop_length=256)
        fr = librosa.fft_frequencies(sr=SR, n_fft=1024)
        g = np.clip(np.log2(np.maximum(fr, 1.0) / 300.0) / 1.5, 0.0, 1.0)
        g = g * np.clip(1.0 - np.log2(np.maximum(fr, 1.0) / 6000.0) / 2.0,
                        0.0, 1.0)
        a = librosa.istft(St * (10.0 ** (float(p["tilt_db"]) * g / 20.0))[
            :, None], hop_length=256, win_length=1024, window="hann",
            center=True, length=len(a))
    pk = np.max(np.abs(a))
    if pk > 0:
        a = a / pk * 0.95
    buf = io.BytesIO()
    sf.write(buf, a, SR, format="WAV")
    return buf.getvalue()


# --------------------------------------------------------------- графика
def band_levels(db, b, is_speech):
    fr, sp = b["freqs"], b["speech"]
    n = min(db.shape[1], len(sp))
    mask = sp[:n] if is_speech else ~sp[:n]
    out = []
    for lo, hi in [(150, 400), (400, 1500), (1500, 4000), (4000, 8000)]:
        mm = (fr >= lo) & (fr < hi)
        sub = db[mm, :n][:, mask]
        out.append(float(10 * np.log10(np.mean(10 ** (sub / 10)) + 1e-14)))
    return out


def draw_spectrogram(fig: Figure, db, title: str, ref_max: float):
    """Спектрограмма 0–8 кГц на общей шкале дБ (fig очищается)."""
    fig.clf()
    ax = fig.add_subplot(111)
    im = ax.imshow(db - ref_max, origin="lower", aspect="auto",
                   cmap="magma", vmin=-70, vmax=0,
                   extent=[0, db.shape[1] * HOP / SR, 0, SR / 2000])
    ax.set_ylim(0, 8)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("с")
    ax.set_ylabel("кГц")
    fig.colorbar(im, ax=ax, pad=0.01, label="дБ")
    fig.tight_layout()
    return fig


def draw_bands(fig: Figure, specs, b):
    """Энергия по полосам: specs = (оригинал, испорчен, починен), дБ."""
    ref_db, dam_db, res_db = specs
    fig.clf()
    ax1 = fig.add_subplot(121)
    ax2 = fig.add_subplot(122)
    edges = ["150–400", "400–1.5k", "1.5–4k", "4–8k"]
    x = np.arange(len(edges))
    for ax, speech_on, title in ((ax1, True, "Речь"),
                                 (ax2, False, "Паузы")):
        lo = band_levels(ref_db, b, speech_on)
        ld = (band_levels(dam_db, b, speech_on)
              if dam_db is not None else [np.nan] * 4)
        lr = (band_levels(res_db, b, speech_on)
              if res_db is not None else [np.nan] * 4)
        ax.bar(x - 0.25, lo, 0.25, label="оригинал")
        ax.bar(x, ld, 0.25, label="испорчен")
        ax.bar(x + 0.25, lr, 0.25, label="починен")
        ax.set_xticks(x, edges, fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
    ax1.legend(fontsize=8)
    fig.tight_layout()
    return fig
