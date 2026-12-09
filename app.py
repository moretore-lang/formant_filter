#!/usr/bin/env python3
"""Веб-приложение Analyzer (Streamlit).

Ядро конвейера и метрик — модуль core.py (общий с app_qt.py).
Режим определяется именем текущей записи:
  * в имени есть «damaged» → «▶ Починить»;
  * «damaged» нет → «▶ Испортить» → создаётся <имя>_damaged.wav,
    он становится текущей записью, интерфейс перерисовывается.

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

# ------------------------------------------------------------ состояние
if "cur_name" not in st.session_state:
    with open(core.DEF_PATH, "rb") as fh:
        st.session_state.cur_bytes = fh.read()
    st.session_state.cur_name = os.path.basename(core.DEF_PATH)
    st.session_state.ref_key = core.REF_PATH   # путь или байты эталона
    st.session_state.result = None
    st.session_state.loaded_sig = None
    st.session_state.just_damaged = False


def _fig_placeholder(title):
    fig = Figure(figsize=(6.2, 3.0), dpi=110)
    ax = fig.add_subplot(111)
    ax.text(0.5, 0.5, "—", transform=ax.transAxes, ha="center",
            va="center", fontsize=26, color="#8a8a8a")
    ax.set_title(title, fontsize=10, color="#8a8a8a")
    ax.set_xticks([])
    ax.set_yticks([])
    return fig


# ---------------------------------------------------------------- UI
st.title("Analyzer")
st.caption("Восстановление речи после стирания формантных гармоник · "
           "конвейер restore.py: детектор дыр → временное заимствование → "
           "ограничитель → гармоническая маска pYIN → ISTFT (нативная фаза)")

cur_name = st.session_state.cur_name
cur_bytes = st.session_state.cur_bytes
ref_key = st.session_state.ref_key
mode = "damaged" if core.is_damaged_name(cur_name) else "clean"

with st.sidebar:
    st.header("Запись")
    up = st.file_uploader("Чистую или damaged-запись (wav/mp3)",
                          type=["wav", "mp3"])
    if up is not None:
        sig = (up.name, up.size)
        if st.session_state.loaded_sig != sig:
            data = up.getvalue()
            st.session_state.loaded_sig = sig
            st.session_state.cur_name = up.name
            st.session_state.cur_bytes = data
            st.session_state.result = None
            st.session_state.just_damaged = False
            if core.is_damaged_name(up.name):
                st.session_state.ref_key = core.find_reference(
                    os.path.join(core.ROOT, up.name))
            else:
                st.session_state.ref_key = data   # эталон — сама запись
            cur_name, cur_bytes = up.name, data
            ref_key = st.session_state.ref_key
            mode = ("damaged" if core.is_damaged_name(cur_name)
                    else "clean")
        st.success(f"Загружен: {up.name}")
    else:
        st.info(f"Текущая: {cur_name}")

    st.header("Пресет серий")
    st.selectbox("Конфигурация", list(PRESETS), key="preset",
                 on_change=apply_preset,
                 disabled=(mode == "clean"))

    with st.expander("Параметры" + (""
                     if mode == "damaged" else " (при порче не нужны)")):
        dis = mode == "clean"
        st.slider("Окно заимствования tmask, кадров", 8, 400,
                  key="p_tmask", disabled=dis,
                  help="±tmask кадров ≈ ±4·tmask мс")
        st.slider("Порог детектора, дБ", 8, 30, key="p_thr", disabled=dis)
        st.slider("Окно детектора, бинов", 8, 64, key="p_win", disabled=dis)
        st.slider("Гармоническая маска, доля f0", 0.05, 0.6, key="p_hw",
                  disabled=dis)
        st.slider("Гейт пауз, дБ от максимума", -70, -30, key="p_gate",
                  disabled=dis)
        st.checkbox("Короткое окно в тихих кадрах (qmask)",
                    key="p_q_on", disabled=dis)
        st.slider("Порог qmask, дБ", -50, -10, key="p_q_db", disabled=dis)
        st.slider("Окно qmask, кадров", 8, 160, key="p_q_t", disabled=dis)
        st.slider("Ограничитель: маржа к P90 уцелевших, дБ", 0, 40,
                  key="p_cap", disabled=dis)
        st.checkbox("Верх ≥ split Гц — только в громких (hi_gate)",
                    key="p_hg", disabled=dis)
        st.slider("Порог hi_gate, дБ", -45, -15, key="p_hg_db",
                  disabled=dis)
        st.slider("Граница split, Гц", 200, 1000, key="p_hg_split",
                  disabled=dis)
        st.checkbox("Ограничитель +26 в громких кадрах", key="p_cl",
                    disabled=dis)
        st.slider("Маржа в громких, дБ", 20, 40, key="p_cl_db",
                  disabled=dis)
        st.checkbox("Ограничитель от P99(tmax) — главные пики",
                    key="p_p99", disabled=dis)
        st.slider("Запас P99, дБ", 0, 15, key="p_p99_db", disabled=dis)
        st.checkbox("Подстройка уровня (lvl_adapt)", key="p_lvl",
                    disabled=dis)
        st.slider("Степень подстройки γ", 0.1, 1.0, key="p_gamma",
                  disabled=dis)
        st.checkbox("Выходной наклон 400–4000 Гц", key="p_tilt",
                    disabled=dis)
        st.slider("Наклон, дБ", 1, 8, key="p_tilt_db", disabled=dis)
        st.checkbox("Кепстральное сглаживание", key="p_cep", disabled=dis)
        st.slider("Квифренция, семплы", 40, 160, key="p_cep_val",
                  disabled=dis)

params = {k: st.session_state[f"p_{k}"] for k in WIDGET_DEFAULTS}
params_json = json.dumps(params, sort_keys=True)

if mode == "clean":
    st.warning(f"Чистая запись **{cur_name}** — нажмите "
               "«▶ Испортить», чтобы создать испорченную копию "
               f"`{os.path.splitext(cur_name)[0]}_damaged`.")
else:
    ref_label = (os.path.basename(ref_key)
                 if isinstance(ref_key, str) else "загруженная запись")
    st.caption(f"Запись: **{cur_name}** (damaged) · "
               f"эталон для метрик: {ref_label}")

label = "▶  Починить" if mode == "damaged" else "▶  Испортить"
row = st.columns(2)
with row[0]:
    clicked = st.button(label, type="primary", use_container_width=True)
with row[1]:
    st.download_button(
        "Скачать результат WAV",
        data=st.session_state.result or b"",
        file_name=(os.path.splitext(cur_name)[0] + "_restored.wav"),
        mime="audio/wav",
        disabled=not st.session_state.result,
        use_container_width=True)

# ------------------------------------------------------------- действия
if clicked and mode == "clean":
    clean_bytes, clean_name = cur_bytes, cur_name
    with st.spinner("Порча записи (шреддер spectral_shredder.py)…"):
        try:
            out = core.damage_bytes(clean_bytes)
        except Exception as ex:  # noqa: BLE001
            st.error(f"Ошибка: {ex}")
            out = None
    if out is not None:
        stem, ext = os.path.splitext(clean_name)
        out_name = stem + "_damaged" + (ext or ".wav")
        out_path = os.path.join(core.ROOT, out_name)
        with open(out_path, "wb") as fh:
            fh.write(out)
        st.session_state.ref_key = clean_bytes   # эталон — чистая запись
        st.session_state.cur_bytes = out
        st.session_state.cur_name = out_name
        st.session_state.result = None
        st.session_state.just_damaged = True
        st.rerun()

# damaged-запись без результата → восстанавливаем сразу (первый показ),
# но не после «Испортить»: там ждём явного «▶ Починить»
if mode == "damaged" and (
        clicked or (st.session_state.result is None
                    and not st.session_state.just_damaged)):
    if clicked:
        st.session_state.just_damaged = False
    with st.spinner("Починка… (первый запуск: оценка f0 ≈ 20–40 с)"):
        try:
            st.session_state.result = core.restore_bytes(
                cur_bytes, params)
            st.session_state.last_params = params_json
        except Exception as ex:  # noqa: BLE001
            st.error(f"Ошибка: {ex}")

# ------------------------------------------------------------- результат
restored = st.session_state.result
if st.session_state.just_damaged:
    st.success(f"Создан `{st.session_state.cur_name}` — нажмите "
               "«▶ Починить».")

if mode == "damaged":
    if (restored is not None
            and st.session_state.get("last_params") != params_json):
        st.warning("Параметры изменены — нажмите «▶ Починить».")

    md = core.perceptual_metrics(cur_bytes, ref_key)
    m = (core.perceptual_metrics(restored, ref_key)
         if restored is not None else None)

    st.subheader("Метрики относительно чистой записи "
                 "(эталон: STOI/ESTOI 1.0000)")
    c = st.columns(4)

    def _fmt(key, v):
        return f"{v:.4f}" if key in ("stoi", "estoi") else f"{v:.1f}"

    def _dfmt(key, v):
        return f"{v:+.4f}" if key in ("stoi", "estoi") else f"{v:+.1f}"

    names = (("stoi", "STOI"), ("estoi", "ESTOI"),
             ("pause", "Паузы, дБ"), ("warble", "Warble, дБ"))
    for col, (key, name) in zip(c, names):
        if m is None:
            col.metric(name, "—")
        else:
            col.metric(name, _fmt(key, m[key]),
                       _dfmt(key, m[key] - md[key]) + " к испорченному")
    st.caption(f"Испорчено: STOI {md['stoi']:.4f} / ESTOI "
               f"{md['estoi']:.4f} · оригинал: 1.0000 / 1.0000")

    st.subheader("Спектрограммы (полоса 0–8 кГц)")
    y_ref = core.bundle(ref_key)["y"]
    y_dam = core.load_audio(cur_bytes)
    y_res = core.load_audio(restored) if restored else None
    ref_max = float(np.max(core.db_spec(y_ref)))
    tabs = st.tabs(["Оригинал", "Испорчен", "Починен"])
    for tab, y, name in zip(
            tabs,
            (y_ref, y_dam, y_res),
            ("Оригинал", "Испорченный", "Восстановленный")):
        with tab:
            if y is None:
                st.pyplot(_fig_placeholder(name), clear_figure=True)
            else:
                fig = Figure(figsize=(6.2, 3.0), dpi=110)
                core.draw_spectrogram(fig, core.db_spec(y), name, ref_max)
                st.pyplot(fig, clear_figure=True)

    st.subheader("Энергия по полосам, дБ")
    figb = Figure(figsize=(9.5, 3.0), dpi=110)
    core.draw_bands(figb,
                    (core.db_spec(y_ref), core.db_spec(y_dam),
                     core.db_spec(y_res) if y_res is not None else None),
                    core.bundle(ref_key))
    st.pyplot(figb, clear_figure=True)

    st.subheader("Прослушивание")
    cc = st.columns(3)
    cc[0].markdown("**Оригинал**")
    cc[0].audio(y_ref, format="audio/wav", sample_rate=SR)
    cc[1].markdown("**Испорчен**")
    cc[1].audio(cur_bytes)
    if restored is not None:
        cc[2].markdown("**Починен**")
        cc[2].audio(restored)
    else:
        cc[2].markdown("_ещё не починен_")
else:
    # чистая запись: показываем только её
    st.subheader("Спектрограммы")
    y_ref = core.load_audio(cur_bytes)
    ref_max = float(np.max(core.db_spec(y_ref)))
    fig = Figure(figsize=(6.2, 3.0), dpi=110)
    core.draw_spectrogram(fig, core.db_spec(y_ref),
                          os.path.basename(cur_name), ref_max)
    st.pyplot(fig, clear_figure=True)
    st.subheader("Прослушивание")
    st.audio(cur_bytes)
