#!/usr/bin/env python3
"""Веб-приложение «Восстановление речи» (Streamlit).

Наглядная работа с конвейером restore.py: загрузка испорченной
записи → пресеты серий / ручные параметры → спектрограммы,
полосовые диаграммы, метрики, A/B-прослушивание, экспорт wav.

Запуск:  .venv/bin/streamlit run app.py
"""
import io
import json
import os

import numpy as np
import librosa
import soundfile as sf
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import restore as R
from evaluate import load as load_ref16
from pystoi import stoi

SR, N_FFT, HOP = 44100, 704, 176
ROOT = os.path.dirname(os.path.abspath(__file__))
REF_PATH = os.path.join(ROOT, "original_voice.mp3")
DEF_PATH = os.path.join(ROOT, "damaged_voice.wav")

st.set_page_config(page_title="Восстановление речи", layout="wide")

# ----------------------------------------------------------------- пресеты
# Ключи = имена виджетов (p_<ключ>). Значения по умолчанию — v15.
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


def apply_preset():
    name = st.session_state["preset"]
    vals = dict(WIDGET_DEFAULTS)
    vals.update(PRESETS[name])
    for k, v in vals.items():
        st.session_state[f"p_{k}"] = v


# значения виджетов — до создания виджетов
for _k, _v in WIDGET_DEFAULTS.items():
    st.session_state.setdefault(f"p_{_k}", _v)

# --------------------------------------------------------------- кэши
@st.cache_resource
def bundle():
    """Оригинал: сигнал, спектр, референс 16 кГц, тихие кадры."""
    y, _ = librosa.load(REF_PATH, sr=None, mono=True)
    y = y / np.max(np.abs(y)) * 0.95
    rms = librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=HOP)[0]
    S = librosa.stft(y, n_fft=N_FFT, hop_length=HOP, win_length=N_FFT,
                     window="hann", center=True)
    mag = np.abs(S)
    m = min(len(rms), mag.shape[1])
    speech = rms[:m] > np.percentile(rms[:m], 15)
    freqs = librosa.fft_frequencies(sr=SR, n_fft=N_FFT)
    ref16 = load_ref16(REF_PATH)
    rms16 = librosa.feature.rms(y=ref16, hop_length=256)[0]
    quiet16 = rms16 < np.percentile(rms16, 15)
    return dict(y=y, speech=speech, freqs=freqs,
                ref16=ref16, quiet16=quiet16)


@st.cache_data
def load_audio(data: bytes) -> np.ndarray:
    y, sr = librosa.load(io.BytesIO(data), sr=None, mono=True)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    pk = np.max(np.abs(y))
    return y / pk * 0.95 if pk > 0 else y


@st.cache_data
def estimate_f0_cached(data: bytes):
    return R.estimate_f0(load_audio(data), SR, HOP, N_FFT, fmin=75.0)


@st.cache_data
def db_spec(y) -> np.ndarray:
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP,
                            win_length=N_FFT, window="hann",
                            center=True))
    return 20 * np.log10(S + R.EPS)


@st.cache_data
def perceptual_metrics(restored: bytes) -> dict:
    b = bundle()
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


# --------------------------------------------------------------- конвейер
def restore_bytes(damaged: bytes, p: dict) -> bytes:
    y = load_audio(damaged)
    S = librosa.stft(y, n_fft=N_FFT, hop_length=HOP, win_length=N_FFT,
                     window="hann", center=True)
    mag, phase = np.abs(S), np.exp(1j * np.angle(S))
    mag_db = 20 * np.log10(mag + R.EPS)
    nb, nt = mag.shape

    notch = R.detect_notches(mag_db, win=int(p["win"]),
                             thr=float(p["thr"]))[0]
    hg = R.harmonic_gate(estimate_f0_cached(damaged), nb, nt, SR, N_FFT,
                         width_frac=float(p["hw"]))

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


def fig_spectrogram(db, title, ref_max):
    fig, ax = plt.subplots(figsize=(6.2, 3.0), dpi=110)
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


# ---------------------------------------------------------------- UI
st.title("Восстановление речи после стирания формантных гармоник")
st.caption("Конвейер restore.py: детектор дыр → временное заимствование → "
           "ограничитель → гармоническая маска pYIN → ISTFT (нативная фаза)")

with st.sidebar:
    st.header("Запись")
    up = st.file_uploader("Испорченная запись (wav/mp3)", type=["wav", "mp3"])
    if up is not None:
        damaged = up.getvalue()
        st.success(f"Загружен: {up.name}")
    else:
        with open(DEF_PATH, "rb") as fh:
            damaged = fh.read()
        st.info("По умолчанию: damaged_voice.wav (алгоритм стирания)")

    st.header("Пресет серий")
    st.selectbox("Конфигурация", list(PRESETS), key="preset",
                 on_change=apply_preset)

    with st.expander("Параметры"):
        st.slider("Окно заимствования tmask, кадров", 8, 400,
                  key="p_tmask", help="±tmask кадров ≈ ±4·tmask мс")
        st.slider("Порог детектора, дБ", 8, 30, key="p_thr")
        st.slider("Окно детектора, бинов", 8, 64, key="p_win")
        st.slider("Гармоническая маска, доля f0", 0.05, 0.6, key="p_hw")
        st.slider("Гейт пауз, дБ от максимума", -70, -30, key="p_gate")
        st.checkbox("Короткое окно в тихих кадрах (qmask)", key="p_q_on")
        st.slider("Порог qmask, дБ", -50, -10, key="p_q_db")
        st.slider("Окно qmask, кадров", 8, 160, key="p_q_t")
        st.slider("Ограничитель: маржа к P90 уцелевших, дБ", 0, 40,
                  key="p_cap")
        st.checkbox("Верх ≥ split Гц — только в громких (hi_gate)",
                    key="p_hg")
        st.slider("Порог hi_gate, дБ", -45, -15, key="p_hg_db")
        st.slider("Граница split, Гц", 200, 1000, key="p_hg_split")
        st.checkbox("Ограничитель +26 в громких кадрах", key="p_cl")
        st.slider("Маржа в громких, дБ", 20, 40, key="p_cl_db")
        st.checkbox("Ограничитель от P99(tmax) — главные пики",
                    key="p_p99")
        st.slider("Запас P99, дБ", 0, 15, key="p_p99_db")
        st.checkbox("Подстройка уровня (lvl_adapt)", key="p_lvl")
        st.slider("Степень подстройки γ", 0.1, 1.0, key="p_gamma")
        st.checkbox("Выходной наклон 400–4000 Гц", key="p_tilt")
        st.slider("Наклон, дБ", 1, 8, key="p_tilt_db")
        st.checkbox("Кепстральное сглаживание", key="p_cep")
        st.slider("Квифренция, семплы", 40, 160, key="p_cep_val")

params = {k: st.session_state[f"p_{k}"] for k in WIDGET_DEFAULTS}
params_json = json.dumps(params, sort_keys=True)

b = bundle()
row = st.columns(2)
with row[0]:
    clicked = st.button("▶ Починить", type="primary",
                        use_container_width=True)
with row[1]:
    st.download_button(
        "Скачать результат WAV",
        data=st.session_state.get("restored", b""),
        file_name="restored.wav", mime="audio/wav",
        disabled="restored" not in st.session_state,
        use_container_width=True)

if clicked or "restored" not in st.session_state:
    with st.spinner("Починка… (первый запуск: оценка f0 ≈ 20–40 с)"):
        try:
            st.session_state["restored"] = restore_bytes(damaged, params)
            st.session_state["last_params"] = params_json
        except Exception as ex:  # noqa: BLE001
            st.error(f"Ошибка: {ex}")

restored = st.session_state.get("restored")
if restored:
    if st.session_state.get("last_params") != params_json:
        st.warning("Параметры изменены — нажмите «▶ Починить».")

    m = perceptual_metrics(restored)
    md = perceptual_metrics(damaged)
    st.subheader("Метрики (STOI / ESTOI — чем выше, тем лучше)")
    c = st.columns(4)
    c[0].metric("STOI", f"{m['stoi']:.4f}",
                f"{m['stoi'] - md['stoi']:+.4f} к испорченному")
    c[1].metric("ESTOI", f"{m['estoi']:.4f}",
                f"{m['estoi'] - md['estoi']:+.4f}")
    c[2].metric("Паузы, дБ", f"{m['pause']:.1f}",
                f"{m['pause'] - md['pause']:+.1f}",
                help="Эталон −32,9 дБ")
    c[3].metric("Warble, дБ", f"{m['warble']:.1f}",
                f"{m['warble'] - md['warble']:+.1f}",
                help="Эталон 22,3 дБ")
    st.caption(f"Испорчено: STOI {md['stoi']:.4f} / ESTOI "
               f"{md['estoi']:.4f} · оригинал: 1.0000 / 1.0000")

    st.subheader("Спектрограммы (полоса 0–8 кГц)")
    y_ref = b["y"]
    y_dam = load_audio(damaged)
    y_res = load_audio(restored)
    ref_max = float(np.max(db_spec(y_ref)))
    tabs = st.tabs(["Оригинал", "Испорчен", "Починен"])
    for tab, y, name in zip(tabs, (y_ref, y_dam, y_res),
                            ("Оригинал", "Испорченный",
                             "Восстановленный")):
        with tab:
            st.pyplot(fig_spectrogram(db_spec(y), name, ref_max),
                      clear_figure=True)

    st.subheader("Энергия по полосам, дБ")
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.0), dpi=110)
    edges = ["150–400", "400–1.5k", "1.5–4k", "4–8k"]
    x = np.arange(len(edges))
    for ax, speech_on, title in ((axes[0], True, "Речь"),
                                 (axes[1], False, "Паузы")):
        lo = band_levels(db_spec(y_ref), b, speech_on)
        ld = band_levels(db_spec(y_dam), b, speech_on)
        lr = band_levels(db_spec(y_res), b, speech_on)
        ax.bar(x - 0.25, lo, 0.25, label="оригинал")
        ax.bar(x, ld, 0.25, label="испорчен")
        ax.bar(x + 0.25, lr, 0.25, label="починен")
        ax.set_xticks(x, edges, fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)

    st.subheader("Прослушивание")
    cc = st.columns(3)
    cc[0].markdown("**Оригинал**")
    cc[0].audio(y_ref, format="audio/wav", sample_rate=SR)
    cc[1].markdown("**Испорчен**")
    cc[1].audio(damaged)
    cc[2].markdown("**Починен**")
    cc[2].audio(restored)
