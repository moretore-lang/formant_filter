#!/usr/bin/env python3
"""Веб-приложение «Восстановление речи» (Streamlit).

Ядро конвейера и метрик — модуль core.py (общий с app_qt.py).

Запуск:  .venv/bin/streamlit run app.py
"""
import json
import os

import numpy as np
import streamlit as st
from matplotlib.figure import Figure

import core
from core import PRESETS, WIDGET_DEFAULTS

SR = core.SR
ROOT = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(page_title="Analyzer",
                   page_icon=os.path.join(core.ROOT, "icon.png"),
                   layout="wide")


def apply_preset():
    name = st.session_state["preset"]
    for k, v in core.params_from_preset(name).items():
        st.session_state[f"p_{k}"] = v


# значения виджетов — до создания виджетов
for _k, _v in WIDGET_DEFAULTS.items():
    st.session_state.setdefault(f"p_{_k}", _v)

# ---------------------------------------------------------------- UI
st.title("Analyzer")
st.caption("Восстановление речи после стирания формантных гармоник · "
           "конвейер restore.py: детектор дыр → временное заимствование → "
           "ограничитель → гармоническая маска pYIN → ISTFT (нативная фаза)")

with st.sidebar:
    st.header("Запись")
    up = st.file_uploader("Испорченная запись (wav/mp3)", type=["wav", "mp3"])
    if up is not None:
        damaged = up.getvalue()
        st.success(f"Загружен: {up.name}")
    else:
        with open(core.DEF_PATH, "rb") as fh:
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

b = core.bundle()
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
            st.session_state["restored"] = core.restore_bytes(damaged,
                                                              params)
            st.session_state["last_params"] = params_json
        except Exception as ex:  # noqa: BLE001
            st.error(f"Ошибка: {ex}")

restored = st.session_state.get("restored")
if restored:
    if st.session_state.get("last_params") != params_json:
        st.warning("Параметры изменены — нажмите «▶ Починить».")

    m = core.perceptual_metrics(restored)
    md = core.perceptual_metrics(damaged)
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
    y_dam = core.load_audio(damaged)
    y_res = core.load_audio(restored)
    ref_max = float(np.max(core.db_spec(y_ref)))
    tabs = st.tabs(["Оригинал", "Испорчен", "Починен"])
    for tab, y, name in zip(tabs, (y_ref, y_dam, y_res),
                            ("Оригинал", "Испорченный",
                             "Восстановленный")):
        with tab:
            fig = Figure(figsize=(6.2, 3.0), dpi=110)
            core.draw_spectrogram(fig, core.db_spec(y), name, ref_max)
            st.pyplot(fig, clear_figure=True)

    st.subheader("Энергия по полосам, дБ")
    figb = Figure(figsize=(9.5, 3.0), dpi=110)
    core.draw_bands(figb,
                    (core.db_spec(y_ref), core.db_spec(y_dam),
                     core.db_spec(y_res)),
                    b)
    st.pyplot(figb, clear_figure=True)

    st.subheader("Прослушивание")
    cc = st.columns(3)
    cc[0].markdown("**Оригинал**")
    cc[0].audio(y_ref, format="audio/wav", sample_rate=SR)
    cc[1].markdown("**Испорчен**")
    cc[1].audio(damaged)
    cc[2].markdown("**Починен**")
    cc[2].audio(restored)
