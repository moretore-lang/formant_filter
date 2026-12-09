#!/usr/bin/env python3
"""Нативное десктопное приложение Analyzer (PySide6).

Одна кнопка работает в двух режимах — режим определяется именем файла:
  * в имени есть «damaged» → запись испорчена → «▶ Починить»;
  * «damaged» нет → чистая запись → «▶ Испортить» (создаётся
    <имя>_damaged.wav, он становится текущим, интерфейс перерисовывается).
Метрики и «Оригинал» считаются относительно чистой записи пары.

Ядро — модуль core.py (общий с веб-версией app.py).

Запуск:  .venv/bin/python app_qt.py
"""
import os
import sys
import tempfile
import threading

import numpy as np
import soundfile as sf
from PySide6.QtCore import Qt, QUrl, QObject, Signal
from PySide6.QtGui import QAction, QIcon
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QGridLayout, QGroupBox, QFormLayout, QScrollArea, QComboBox,
    QPushButton, QLabel, QCheckBox, QSlider, QSpinBox, QDoubleSpinBox,
    QFileDialog, QTabWidget, QMessageBox, QSizePolicy,
)
try:
    from PySide6.QtMultimedia import QMediaPlayer, QAudioOutput
    HAVE_MM = True
except Exception:  # noqa: BLE001 — нет системных аудиобиблиотек
    HAVE_MM = False
    QMediaPlayer = QAudioOutput = None
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

import core
from core import PRESETS, WIDGET_DEFAULTS


class WinSignals(QObject):
    stage = Signal(str)
    done = Signal(object)
    fail = Signal(str)


def _draw_placeholder(fig, title):
    """Пустая спектрограмма — прочерк, данных ещё нет."""
    fig.clf()
    ax = fig.add_subplot(111)
    ax.text(0.5, 0.5, "—", transform=ax.transAxes, ha="center",
            va="center", fontsize=26, color="#8a8a8a")
    ax.set_title(title, fontsize=10, color="#8a8a8a")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#3a3a3a")


def app_icon():
    """Иконка приложения: icon.ico, при неудаче загрузки — icon.png."""
    base = os.path.dirname(os.path.abspath(__file__))
    icon = QIcon(os.path.join(base, "icon.ico"))
    if icon.isNull():
        icon = QIcon(os.path.join(base, "icon.png"))
    return icon


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Analyzer")
        self.setWindowIcon(app_icon())
        self.resize(1420, 920)
        self.sig = WinSignals()
        self.sig.stage.connect(self._on_stage)
        self.sig.done.connect(self._on_done)
        self.sig.fail.connect(self._on_fail)

        self.w = {}          # ключ → слайдер параметра
        self.spin = {}       # ключ → поле точного ввода
        self._scale = {}     # ключ → масштаб слайдера
        self.result = None   # байты восстановленного wav
        self.tmpdir = tempfile.mkdtemp(prefix="formant_qt_")
        self.paths = {}      # ключ → временный wav для плеера

        # текущая запись: путь, байты, чистый эталон пары
        self.current_path = core.DEF_PATH
        with open(core.DEF_PATH, "rb") as fh:
            self.current_bytes = fh.read()
        self.ref_path = core.find_reference(self.current_path)

        self._build_ui()
        self._load_preset(0)
        self._sync_mode_ui()
        # автозапуск при старте (damaged_voice.wav → сразу восстановление)
        self._run()

    # ------------------------------------------------------------ режим
    @property
    def mode(self):
        """damaged — запись испорчена (восстанавливаем); clean — чистая."""
        return ("damaged" if core.is_damaged_name(self.current_path)
                else "clean")

    def _sync_mode_ui(self):
        """Перерисовать элементы под текущую запись."""
        name = os.path.basename(self.current_path)
        self.lbl_file.setText(name)
        self.lbl_file.setToolTip(self.current_path)
        if self.mode == "damaged":
            self.btn_run.setText("▶  Починить")
            self.lbl_mode.setText(
                "режим: восстановление · эталон: "
                + os.path.basename(self.ref_path))
            self.grp_par.setEnabled(True)
            self.combo.setEnabled(True)
        else:
            out = os.path.basename(
                core.damaged_path_for(self.current_path))
            self.btn_run.setText("▶  Испортить")
            self.lbl_mode.setText(
                "режим: порча · будет создан файл " + out)
            # параметры restore.py при порче не участвуют
            self.grp_par.setEnabled(False)
            self.combo.setEnabled(False)

    def _set_current(self, path, data, ref_path=None):
        """Сменить текущую запись и очистить результаты."""
        self.current_path = path
        self.current_bytes = data
        self.ref_path = ref_path or core.find_reference(path)
        self.result = None
        self.paths = {}
        self._sync_mode_ui()

    # ------------------------------------------------------------ UI
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)

        # ---- левая колонка: запись, пресет, параметры
        left = QWidget()
        left.setFixedWidth(400)
        lv = QVBoxLayout(left)

        grp_file = QGroupBox("Запись")
        gf = QVBoxLayout(grp_file)
        btn_open = QPushButton("Открыть файл…")
        btn_open.clicked.connect(self._open_file)
        gf.addWidget(btn_open)
        self.lbl_file = QLabel(os.path.basename(self.current_path))
        self.lbl_file.setWordWrap(True)
        gf.addWidget(self.lbl_file)
        self.lbl_mode = QLabel("")
        self.lbl_mode.setWordWrap(True)
        gf.addWidget(self.lbl_mode)
        lv.addWidget(grp_file)

        grp_p = QGroupBox("Пресет серий")
        gp = QVBoxLayout(grp_p)
        self.combo = QComboBox()
        self.combo.addItems(list(PRESETS))
        self.combo.currentIndexChanged.connect(self._load_preset)
        gp.addWidget(self.combo)
        lv.addWidget(grp_p)

        self.btn_run = QPushButton("▶  Починить")
        self.btn_run.setMinimumHeight(40)
        self.btn_run.setStyleSheet("font-weight: bold;")
        self.btn_run.clicked.connect(self._run)
        lv.addWidget(self.btn_run)
        self.lbl_stage = QLabel("")
        self.lbl_stage.setWordWrap(True)
        lv.addWidget(self.lbl_stage)

        self.grp_par = QGroupBox("Параметры restore.py")
        form = QFormLayout(self.grp_par)
        self._add_slider(form, "tmask", "Окно заимствования, кадров",
                         8, 400)
        self._add_slider(form, "thr", "Порог детектора, дБ", 8, 30)
        self._add_slider(form, "win", "Окно детектора, бинов", 8, 64)
        self._add_slider(form, "hw", "Гарм. маска, доля f0",
                         5, 60, fmt="%.2f", scale=100)
        self._add_slider(form, "gate", "Гейт пауз, дБ", -70, -30)
        self._add_check(form, "q_on", "Короткое окно (qmask)")
        self._add_slider(form, "q_db", "Порог qmask, дБ", -50, -10)
        self._add_slider(form, "q_t", "Окно qmask, кадров", 8, 160)
        self._add_slider(form, "cap", "Маржа к P90, дБ", 0, 40)
        self._add_check(form, "hg", "Верх ≥ split в громких")
        self._add_slider(form, "hg_db", "Порог hi_gate, дБ", -45, -15)
        self._add_slider(form, "hg_split", "Граница split, Гц",
                         200, 1000, step=50)
        self._add_check(form, "cl", "Кап +26 в громких")
        self._add_slider(form, "cl_db", "Маржа в громких, дБ", 20, 40)
        self._add_check(form, "p99", "Кап от P99(tmax)")
        self._add_slider(form, "p99_db", "Запас P99, дБ", 0, 15)
        self._add_check(form, "lvl", "Подстройка уровня")
        self._add_slider(form, "gamma", "Степень γ", 10, 100,
                         fmt="%.2f", scale=100, step=5)
        self._add_check(form, "tilt", "Выходной наклон")
        self._add_slider(form, "tilt_db", "Наклон, дБ", 1, 8)
        self._add_check(form, "cep", "Кепстральное сглаживание")
        self._add_slider(form, "cep_val", "Квифренция, семплы",
                         40, 160)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.grp_par)
        lv.addWidget(scroll, stretch=1)

        # ---- правая часть: вкладки
        tabs = QTabWidget()

        # вкладка спектрограмм
        spec_page = QWidget()
        sv = QVBoxLayout(spec_page)
        self.spec_figs, self.spec_canvases = [], []
        for title in ("Оригинал", "Испорченный", "Восстановленный"):
            fig = Figure(figsize=(8.0, 2.35), dpi=100)
            canvas = FigureCanvasQTAgg(fig)
            canvas.setMinimumHeight(210)
            sv.addWidget(canvas)
            self.spec_figs.append(fig)
            self.spec_canvases.append(canvas)
        tabs.addTab(spec_page, "Спектрограммы")

        # вкладка полос
        bands_page = QWidget()
        bv = QVBoxLayout(bands_page)
        self.fig_bands = Figure(figsize=(9.5, 3.6), dpi=100)
        self.canvas_bands = FigureCanvasQTAgg(self.fig_bands)
        bv.addWidget(self.canvas_bands)
        bv.addStretch(1)
        tabs.addTab(bands_page, "Полосы речь/паузы")

        # вкладка итогов: метрики + прослушивание + экспорт
        res_page = QWidget()
        rv = QVBoxLayout(res_page)

        grp_m = QGroupBox("Метрики относительно чистой записи "
                          "(эталон: STOI/ESTOI 1.0000)")
        grid = QGridLayout(grp_m)
        grid.setHorizontalSpacing(18)
        hdr = ["", "Значение", "Δ к испорченному"]
        for j, h in enumerate(hdr):
            lab = QLabel(f"<b>{h}</b>" if h else "")
            grid.addWidget(lab, 0, j)
        self.metric_labels = {}
        for i, (key, name) in enumerate(
                (("stoi", "STOI"), ("estoi", "ESTOI"),
                 ("pause", "Паузы, дБ"), ("warble", "Warble, дБ")), 1):
            grid.addWidget(QLabel(f"<b>{name}</b>"), i, 0)
            val = QLabel("—"); val.setMinimumWidth(90)
            delta = QLabel("—"); delta.setMinimumWidth(130)
            grid.addWidget(val, i, 1)
            grid.addWidget(delta, i, 2)
            self.metric_labels[key] = (val, delta)
        self.lbl_damaged = QLabel("")
        grid.addWidget(self.lbl_damaged, 5, 0, 1, 3)
        rv.addWidget(grp_m)

        grp_a = QGroupBox("Прослушивание (A/B)")
        av = QHBoxLayout(grp_a)
        self.players, self.play_buttons = {}, {}
        for key, name in (("orig", "▶ Оригинал"), ("dam", "▶ Испорчен"),
                          ("res", "▶ Починен")):
            btn = QPushButton(name)
            btn.setEnabled(False)
            btn.clicked.connect(lambda _=False, k=key: self._toggle(k))
            av.addWidget(btn)
            if HAVE_MM:
                player = QMediaPlayer(self)
                player.setAudioOutput(QAudioOutput(self))
                if player.error() == QMediaPlayer.NoError:
                    self.players[key] = player
                else:
                    btn.setToolTip(
                        "Аудиобэкенд недоступен в этой системе")
            else:
                btn.setToolTip(
                    "Аудиобэкенд недоступен в этой системе")
            self.play_buttons[key] = btn
        rv.addWidget(grp_a)

        btn_row = QHBoxLayout()
        self.btn_export = QPushButton("Экспорт WAV…")
        self.btn_export.setEnabled(False)
        self.btn_export.clicked.connect(self._export)
        btn_row.addWidget(self.btn_export)
        btn_row.addStretch(1)
        rv.addLayout(btn_row)
        rv.addStretch(1)
        tabs.addTab(res_page, "Итоги и прослушивание")

        root.addWidget(left)
        root.addWidget(tabs, stretch=1)
        self.tabs = tabs

        self.statusBar().showMessage("Готово")

    def _add_slider(self, form, key, name, lo, hi, fmt="%d",
                    scale=1, step=1):
        row = QWidget()
        hl = QHBoxLayout(row)
        hl.setContentsMargins(0, 0, 0, 0)
        s = QSlider(Qt.Horizontal)
        s.setRange(lo, hi)
        s.setSingleStep(step)
        s.setValue(int(round(WIDGET_DEFAULTS[key] * scale)))

        # поле точного ввода, синхронизировано со слайдером в обе стороны
        if scale != 1:
            spin = QDoubleSpinBox()
            spin.setRange(lo / scale, hi / scale)
            spin.setDecimals(2)
            spin.setSingleStep(step / scale if step > 1 else 0.01)
            spin.setValue(WIDGET_DEFAULTS[key])
        else:
            spin = QSpinBox()
            spin.setRange(lo, hi)
            spin.setSingleStep(step)
            spin.setValue(int(WIDGET_DEFAULTS[key]))
        spin.setFixedWidth(74)
        spin.setKeyboardTracking(False)  # значение — по Enter/смене фокуса

        s.valueChanged.connect(
            lambda v, sp=spin, sc=scale:
                sp.setValue(v / sc if sc != 1 else v))
        spin.valueChanged.connect(
            lambda v, sl=s, sc=scale: sl.setValue(int(round(v * sc))))
        hl.addWidget(s, stretch=1)
        hl.addWidget(spin)
        form.addRow(name, row)
        self.w[key] = s
        self.spin[key] = spin
        self._scale[key] = scale

    def _add_check(self, form, key, name):
        cb = QCheckBox()
        cb.setChecked(bool(WIDGET_DEFAULTS[key]))
        form.addRow(name, cb)
        self.w[key] = cb
        self._scale[key] = 1

    def _load_preset(self, idx):
        if idx < 0:
            return
        vals = core.params_from_preset(list(PRESETS)[idx])
        for k, w in self.w.items():
            v = vals[k]
            if isinstance(w, QCheckBox):
                w.setChecked(bool(v))
            else:
                w.blockSignals(True)
                w.setValue(int(round(v * self._scale[k])))
                w.blockSignals(False)
                # обновить подписи значений
                w.valueChanged.emit(w.value())

    def get_params(self) -> dict:
        p = {}
        for k, w in self.w.items():
            if isinstance(w, QCheckBox):
                p[k] = w.isChecked()
            else:
                sc = self._scale[k]
                p[k] = w.value() / sc if sc != 1 else w.value()
        return p

    # --------------------------------------------------------- действия
    def _open_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Открыть запись (чистую или damaged)", "",
            "Аудио (*.wav *.mp3 *.flac *.ogg);;Все (*)")
        if not path:
            return
        with open(path, "rb") as fh:
            data = fh.read()
        self._set_current(path, data)
        if self.mode == "damaged":
            self._run()                      # сразу восстанавливаем
        else:
            self._render_empty()
            self.lbl_stage.setText("")
            self.statusBar().showMessage(
                "Чистая запись — нажмите «Испортить»")

    def _run(self):
        params = self.get_params()
        self.btn_run.setEnabled(False)
        self.lbl_stage.setText("Запуск…")
        if self.mode == "clean":
            threading.Thread(target=self._worker_damage,
                             args=(self.current_bytes,
                                   self.current_path),
                             daemon=True).start()
        else:
            threading.Thread(target=self._worker_restore,
                             args=(self.current_bytes, params,
                                   self.ref_path),
                             daemon=True).start()

    def _worker_restore(self, damaged, params, ref_path):
        try:
            out = core.restore_bytes(damaged, params,
                                     progress=self.sig.stage.emit)
            self.sig.stage.emit("Метрики и графика…")
            m = core.perceptual_metrics(out, ref_path)
            md = core.perceptual_metrics(damaged, ref_path)
            b = core.bundle(ref_path)
            y_ref, y_dam = b["y"], core.load_audio(damaged)
            y_res = core.load_audio(out)
            specs = tuple(core.db_spec(y)
                          for y in (y_ref, y_dam, y_res))
            ref_max = float(np.max(specs[0]))
            self.sig.done.emit(dict(kind="restore", restored=out,
                                    m=m, md=md, specs=specs,
                                    ref_max=ref_max))
        except Exception as ex:  # noqa: BLE001
            self.sig.fail.emit(str(ex))

    def _worker_damage(self, clean_bytes, clean_path):
        try:
            out = core.damage_bytes(clean_bytes,
                                    progress=self.sig.stage.emit)
            self.sig.stage.emit("Сохранение испорченной копии…")
            out_path = core.damaged_path_for(clean_path)
            with open(out_path, "wb") as fh:
                fh.write(out)
            md = core.perceptual_metrics(out, clean_path)
            b = core.bundle(clean_path)
            specs = (core.db_spec(b["y"]),
                     core.db_spec(core.load_audio(out)), None)
            ref_max = float(np.max(specs[0]))
            self.sig.done.emit(dict(kind="damage", damaged=out,
                                    path=out_path, md=md,
                                    specs=specs, ref_max=ref_max,
                                    ref_path=clean_path))
        except Exception as ex:  # noqa: BLE001
            self.sig.fail.emit(str(ex))

    def _on_stage(self, msg):
        self.lbl_stage.setText(msg)
        self.statusBar().showMessage(msg)

    def _on_fail(self, msg):
        self.btn_run.setEnabled(True)
        self.lbl_stage.setText("")
        QMessageBox.critical(self, "Ошибка", msg)
        self.statusBar().showMessage("Ошибка: " + msg)

    def _on_done(self, res):
        self.btn_run.setEnabled(True)
        if res.get("kind") == "damage":
            self._on_damage_done(res)
        else:
            self._on_restore_done(res)

    def _on_restore_done(self, res):
        self.result = res["restored"]
        self._render(res["specs"], res["ref_max"],
                     res["m"], res["md"],
                     dam_bytes=self.current_bytes,
                     res_bytes=self.result)
        self.lbl_stage.setText("Готово")
        self.statusBar().showMessage(
            f"Готово · STOI {res['m']['stoi']:.4f} · "
            f"ESTOI {res['m']['estoi']:.4f}")

    def _on_damage_done(self, res):
        # испорченная копия становится текущей записью
        with open(res["path"], "rb") as fh:
            data = fh.read()
        self._set_current(res["path"], data,
                          ref_path=res["ref_path"])
        self._render(res["specs"], res["ref_max"],
                     None, res["md"],
                     dam_bytes=data, res_bytes=None)
        self.lbl_stage.setText("Готово — запись испорчена")
        self.statusBar().showMessage(
            "Испорчено: " + os.path.basename(res["path"])
            + " — нажмите «Починить»")

    # --------------------------------------------------------- отрисовка
    def _render_empty(self):
        """Нет результатов: только чистая запись."""
        b = core.bundle(self.ref_path
                        if self.mode == "damaged" else self.current_bytes)
        ref_db = core.db_spec(b["y"])
        self._render((ref_db, None, None),
                     float(np.max(ref_db)),
                     None, None,
                     dam_bytes=(self.current_bytes
                                if self.mode == "damaged" else None),
                     res_bytes=None)

    def _render(self, specs, ref_max, m, md, dam_bytes, res_bytes):
        b = core.bundle(self.ref_path if self.mode == "damaged"
                        else self.current_bytes)

        # спектрограммы (None → прочерк)
        titles = ("Оригинал", "Испорченный", "Восстановленный")
        for fig, canvas, db, title in zip(self.spec_figs,
                                          self.spec_canvases,
                                          specs, titles):
            if db is None:
                _draw_placeholder(fig, title)
            else:
                core.draw_spectrogram(fig, db, title, ref_max)
            canvas.draw_idle()

        # полосы
        core.draw_bands(self.fig_bands, specs, b)
        self.canvas_bands.draw_idle()

        # метрики
        self._render_metrics(m, md)

        # плееры
        self.paths = {}
        p_orig = os.path.join(self.tmpdir, "orig.wav")
        sf.write(p_orig, b["y"], core.SR, format="WAV")
        self.paths["orig"] = p_orig
        if dam_bytes is not None:
            p_dam = os.path.join(self.tmpdir, "dam.wav")
            with open(p_dam, "wb") as fh:
                fh.write(dam_bytes)
            self.paths["dam"] = p_dam
        if res_bytes is not None:
            p_res = os.path.join(self.tmpdir, "res.wav")
            with open(p_res, "wb") as fh:
                fh.write(res_bytes)
            self.paths["res"] = p_res
        for key in ("orig", "dam", "res"):
            self.play_buttons[key].setEnabled(
                HAVE_MM and key in self.paths)
        self.btn_export.setEnabled(res_bytes is not None)

    def _render_metrics(self, m, md):
        def fmt(key, val):
            return f"{val:.4f}" if key in ("stoi", "estoi") \
                else f"{val:.1f}"

        def dfmt(key, val):
            return f"{val:+.4f}" if key in ("stoi", "estoi") \
                else f"{val:+.1f}"

        for key, (val, delta) in self.metric_labels.items():
            if m is None:
                val.setText("—")
                delta.setText("—")
            else:
                val.setText(fmt(key, m[key]))
                delta.setText(dfmt(key, m[key] - md[key])
                             if md else "—")
        if md:
            self.lbl_damaged.setText(
                f"Испорчено: STOI {md['stoi']:.4f} / ESTOI "
                f"{md['estoi']:.4f}")
        else:
            self.lbl_damaged.setText("")

    def _toggle(self, key):
        if key not in self.paths or key not in self.players:
            return
        player = self.players[key]
        if player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            player.stop()
            return
        for k, p in self.players.items():
            if k != key:
                p.stop()
        player.setSource(QUrl.fromLocalFile(self.paths[key]))
        player.play()

    def _export(self):
        if not self.result:
            return
        default = (os.path.splitext(
            os.path.basename(self.current_path))[0] + "_restored.wav")
        path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить восстановленный WAV", default,
            "WAV (*.wav)")
        if not path:
            return
        with open(path, "wb") as fh:
            fh.write(self.result)
        self.statusBar().showMessage(f"Сохранено: {path}")

    def closeEvent(self, ev):
        for p in self.players.values():
            p.stop()
        super().closeEvent(ev)


def ensure_fonts(app):
    """Нет системных шрифтов (headless) — подключить DejaVu из matplotlib."""
    from PySide6.QtGui import QFontDatabase
    fams = QFontDatabase.families()
    if fams and fams[0]:
        return
    import matplotlib
    ttf = os.path.join(os.path.dirname(matplotlib.__file__),
                       "mpl-data", "fonts", "ttf", "DejaVuSans.ttf")
    if os.path.exists(ttf):
        QFontDatabase.addApplicationFont(ttf)


def install_dark_theme(app):
    """Тёмное оформление в стиле референса: панели #262626, фон #1b1b1b,
    синий акцент #2f7be0, серые кнопки, светлый текст."""
    from PySide6.QtGui import QPalette, QColor

    pal = QPalette()
    pal.setColor(QPalette.Window, QColor("#1b1b1b"))
    pal.setColor(QPalette.WindowText, QColor("#e6e6e6"))
    pal.setColor(QPalette.Base, QColor("#1f1f1f"))
    pal.setColor(QPalette.AlternateBase, QColor("#262626"))
    pal.setColor(QPalette.ToolTipBase, QColor("#262626"))
    pal.setColor(QPalette.ToolTipText, QColor("#e6e6e6"))
    pal.setColor(QPalette.Text, QColor("#e6e6e6"))
    pal.setColor(QPalette.Button, QColor("#262626"))
    pal.setColor(QPalette.ButtonText, QColor("#e6e6e6"))
    pal.setColor(QPalette.BrightText, QColor("#ff6b6b"))
    pal.setColor(QPalette.Link, QColor("#2f7be0"))
    pal.setColor(QPalette.Highlight, QColor("#2f7be0"))
    pal.setColor(QPalette.HighlightedText, QColor("#ffffff"))
    pal.setColor(QPalette.Disabled, QPalette.Text, QColor("#777777"))
    pal.setColor(QPalette.Disabled, QPalette.WindowText, QColor("#777777"))
    pal.setColor(QPalette.Disabled, QPalette.ButtonText, QColor("#777777"))
    app.setPalette(pal)

    check = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "check.png")
    check = check.replace("\\", "/")
    app.setStyleSheet(f"""
        QWidget {{ color: #e6e6e6; font-size: 12px; }}
        QMainWindow {{ background: #1b1b1b; }}
        QGroupBox {{
            background: #262626; border: 1px solid #3a3a3a;
            border-radius: 6px; margin-top: 10px; padding-top: 6px;
        }}
        QGroupBox::title {{
            subcontrol-origin: margin; left: 10px; padding: 0 4px;
            color: #bdbdbd;
        }}
        QPushButton {{
            background: #3d3d3d; color: #e6e6e6;
            border: 1px solid #4a4a4a; border-radius: 5px;
            padding: 6px 12px;
        }}
        QPushButton:hover {{ background: #4a4a4a; }}
        QPushButton:pressed {{ background: #2f7be0; }}
        QPushButton:disabled {{ background: #2a2a2a; color: #777777; }}
        QPushButton#run {{
            background: #3d3d3d; font-weight: bold;
        }}
        QSlider {{ min-width: 80px; }}
        QSlider::groove:horizontal {{
            height: 6px; background: #4a4a4a; border-radius: 3px;
        }}
        QSlider::sub-page:horizontal {{
            background: #2f7be0; border-radius: 3px;
        }}
        QSlider::handle:horizontal {{
            background: #9a9a9a; width: 14px; margin: -5px 0;
            border-radius: 7px;
        }}
        QSlider::handle:horizontal:hover {{ background: #c0c0c0; }}
        QCheckBox {{ spacing: 6px; }}
        QCheckBox::indicator {{
            width: 16px; height: 16px; border-radius: 3px;
            border: 1px solid #666666; background: #1f1f1f;
        }}
        QCheckBox::indicator:checked {{
            background: #2f7be0; border-color: #2f7be0;
            image: url({check});
        }}
        QCheckBox::indicator:hover {{ border-color: #2f7be0; }}
        QComboBox {{
            background: #1f1f1f; border: 1px solid #4a4a4a;
            border-radius: 4px; padding: 4px 8px; color: #e6e6e6;
        }}
        QComboBox:hover {{ border-color: #2f7be0; }}
        QComboBox:disabled {{ color: #777777; }}
        QComboBox QAbstractItemView {{
            background: #262626; color: #e6e6e6;
            selection-background-color: #2f7be0;
            selection-color: #ffffff; border: 1px solid #4a4a4a;
        }}
        QSpinBox, QDoubleSpinBox {{
            background: #1f1f1f; border: 1px solid #4a4a4a;
            border-radius: 4px; padding: 2px 6px; color: #e6e6e6;
        }}
        QSpinBox:hover, QDoubleSpinBox:hover {{ border-color: #2f7be0; }}
        QGroupBox:disabled {{ color: #777777; }}
        QTabWidget::pane {{
            border: 1px solid #3a3a3a; background: #1b1b1b;
        }}
        QTabBar::tab {{
            background: #262626; color: #bdbdbd;
            padding: 8px 16px; border: 1px solid #3a3a3a;
            border-bottom: none;
            border-top-left-radius: 5px; border-top-right-radius: 5px;
        }}
        QTabBar::tab:selected {{ background: #1b1b1b; color: #ffffff; }}
        QTabBar::tab:hover {{ background: #333333; }}
        QStatusBar {{ background: #161616; color: #bdbdbd; }}
        QScrollArea {{ border: none; background: transparent; }}
        QScrollBar:vertical {{
            background: #1b1b1b; width: 12px; border: none;
        }}
        QScrollBar::handle:vertical {{
            background: #444444; border-radius: 6px; min-height: 30px;
        }}
        QScrollBar::handle:vertical:hover {{ background: #5a5a5a; }}
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
            height: 0;
        }}
        QToolTip {{
            background: #262626; color: #e6e6e6;
            border: 1px solid #4a4a4a; padding: 4px;
        }}
    """)


def _set_appusermodelid():
    """Windows: собственное имя приложения на панели задач.

    Без него окна pythonw.exe (наше приложение, IDLE и т.п.) Windows
    склеивает в одну кнопку со своей подписью и иконкой pythonw.
    """
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
                "Moretore.Lang.Analyzer")
        except Exception:
            pass


def main():
    _set_appusermodelid()           # до создания окон
    app = QApplication(sys.argv)
    app.setWindowIcon(app_icon())   # панель задач: иконка процесса
    ensure_fonts(app)
    app.setStyle("Fusion")
    install_dark_theme(app)
    win = MainWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
