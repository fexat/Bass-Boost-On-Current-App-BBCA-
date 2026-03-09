import sys
from typing import Optional

from PyQt5 import QtCore, QtWidgets, QtGui
import numpy as np
import pyqtgraph as pg
import sounddevice as sd

from audio_engine import AudioEngine


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("AI Bass Equalizer (Prototype)")
        self.resize(1100, 700)

        self.engine = AudioEngine()
        self.in_devices: list[int] = []
        self.out_devices: list[int] = []

        central = QtWidgets.QWidget()
        self.setCentralWidget(central)

        main_layout = QtWidgets.QVBoxLayout(central)

        # Верхняя панель управления
        controls_layout = QtWidgets.QGridLayout()

        # Кнопки старт/стоп
        self.btn_start = QtWidgets.QPushButton("Старт")
        self.btn_stop = QtWidgets.QPushButton("Стоп")
        self.btn_stop.setEnabled(False)

        controls_layout.addWidget(self.btn_start, 0, 0)
        controls_layout.addWidget(self.btn_stop, 0, 1)

        # Пресеты
        controls_layout.addWidget(QtWidgets.QLabel("Пресет:"), 0, 2)
        self.combo_preset = QtWidgets.QComboBox()
        self.combo_preset.addItems(["Custom", "Музыка", "Фильмы", "Игры"])
        controls_layout.addWidget(self.combo_preset, 0, 3)

        # Режим AI
        self.chk_ai = QtWidgets.QCheckBox("AI авто-бас")
        self.chk_ai.setChecked(True)
        controls_layout.addWidget(self.chk_ai, 0, 4)

        # Выбор устройств под Virtual Cable:
        # - Источник: обычно `CABLE Output` (виртуальный кабель, 2 in, 0 out).
        # - Выход: любые реальные колонки/наушники.
        controls_layout.addWidget(QtWidgets.QLabel("Источник (Virtual Cable / системный звук):"), 1, 0)
        self.combo_in = QtWidgets.QComboBox()
        controls_layout.addWidget(self.combo_in, 1, 1, 1, 3)

        controls_layout.addWidget(QtWidgets.QLabel("Выход (колонки/наушники):"), 2, 0)
        self.combo_out = QtWidgets.QComboBox()
        controls_layout.addWidget(self.combo_out, 2, 1, 1, 3)

        self.populate_devices()

        # Бас-гейн
        self.slider_bass = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider_bass.setMinimum(-12)
        self.slider_bass.setMaximum(18)
        self.slider_bass.setValue(6)
        self.lbl_bass = QtWidgets.QLabel("Бас: 6 dB")

        controls_layout.addWidget(self.lbl_bass, 3, 0)
        controls_layout.addWidget(self.slider_bass, 3, 1, 1, 3)

        # Мастер-громкость
        self.slider_master = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider_master.setMinimum(-24)
        self.slider_master.setMaximum(12)
        self.slider_master.setValue(0)
        self.lbl_master = QtWidgets.QLabel("Громкость: 0 dB")

        controls_layout.addWidget(self.lbl_master, 4, 0)
        controls_layout.addWidget(self.slider_master, 4, 1, 1, 3)

        # Чувствительность AI
        self.slider_ai = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider_ai.setMinimum(0)
        self.slider_ai.setMaximum(100)
        self.slider_ai.setValue(50)
        self.lbl_ai = QtWidgets.QLabel("Чувствительность AI: 0.50")

        controls_layout.addWidget(self.lbl_ai, 5, 0)
        controls_layout.addWidget(self.slider_ai, 5, 1, 1, 3)

        # Диапазон баса
        self.spin_low = QtWidgets.QSpinBox()
        self.spin_low.setRange(10, 500)
        self.spin_low.setValue(20)
        self.spin_high = QtWidgets.QSpinBox()
        self.spin_high.setRange(50, 1000)
        self.spin_high.setValue(200)

        controls_layout.addWidget(QtWidgets.QLabel("Диапазон баса (Гц):"), 6, 0)
        controls_layout.addWidget(self.spin_low, 6, 1)
        controls_layout.addWidget(self.spin_high, 6, 2)

        main_layout.addLayout(controls_layout)

        # Нижняя часть: спектр и эквалайзер
        graphs_layout = QtWidgets.QHBoxLayout()

        # Спектр-анализатор
        self.plot_spectrum = pg.PlotWidget(title="FFT спектр")
        self.plot_spectrum.setLogMode(x=True, y=False)
        self.plot_spectrum.setYRange(-90, 10)
        self.curve_spectrum = self.plot_spectrum.plot(pen="c")
        graphs_layout.addWidget(self.plot_spectrum, 3)

        # Простейший графический эквалайзер (визуальный)
        self.plot_eq = pg.PlotWidget(title="Графический эквалайзер (визуализация)")
        self.plot_eq.setYRange(-12, 18)
        self.bar_freqs = np.array([31, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000])
        self.bar_values = np.zeros_like(self.bar_freqs, dtype=float)
        bg = pg.BarGraphItem(x=np.arange(len(self.bar_freqs)), height=self.bar_values, width=0.8)
        self.eq_bars = bg
        self.plot_eq.addItem(bg)
        self.plot_eq.getAxis("bottom").setTicks(
            [[(i, f"{int(f)} Hz") for i, f in enumerate(self.bar_freqs)]]
        )

        graphs_layout.addWidget(self.plot_eq, 2)

        main_layout.addLayout(graphs_layout)

        # Таймер для обновления визуализации
        self.timer = QtCore.QTimer()
        self.timer.setInterval(50)  # 20 FPS
        self.timer.timeout.connect(self.update_visuals)

        # Сигналы
        self.btn_start.clicked.connect(self.on_start)
        self.btn_stop.clicked.connect(self.on_stop)
        self.slider_bass.valueChanged.connect(self.on_bass_change)
        self.slider_master.valueChanged.connect(self.on_master_change)
        self.slider_ai.valueChanged.connect(self.on_ai_change)
        self.chk_ai.stateChanged.connect(self.on_ai_toggle)
        self.spin_low.valueChanged.connect(self.on_bass_band_change)
        self.spin_high.valueChanged.connect(self.on_bass_band_change)
        self.combo_preset.currentIndexChanged.connect(self.on_preset_change)

        # начальная передача параметров
        self.push_params_to_engine()

    # ---------- Обработчики UI ----------

    def on_start(self) -> None:
        try:
            in_dev = None
            out_dev = None
            if self.in_devices:
                idx = self.combo_in.currentIndex()
                if 0 <= idx < len(self.in_devices):
                    in_dev = self.in_devices[idx]
            if self.out_devices:
                idx = self.combo_out.currentIndex()
                if 0 <= idx < len(self.out_devices):
                    out_dev = self.out_devices[idx]

            self.engine.start(input_device=in_dev, output_device=out_dev)
            self.btn_start.setEnabled(False)
            self.btn_stop.setEnabled(True)
            self.timer.start()
        except Exception as e:  # noqa: BLE001
            QtWidgets.QMessageBox.critical(self, "Ошибка", f"Не удалось запустить аудио:\n{e}")

    def on_stop(self) -> None:
        self.timer.stop()
        self.engine.stop()
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)

    def on_bass_change(self, value: int) -> None:
        self.lbl_bass.setText(f"Бас: {value} dB")
        self.push_params_to_engine()

    def on_master_change(self, value: int) -> None:
        self.lbl_master.setText(f"Громкость: {value} dB")
        self.push_params_to_engine()

    def on_ai_change(self, value: int) -> None:
        v = value / 100.0
        self.lbl_ai.setText(f"Чувствительность AI: {v:.2f}")
        self.push_params_to_engine()

    def on_ai_toggle(self, state: int) -> None:
        _ = state
        self.push_params_to_engine()

    def on_bass_band_change(self, _: int) -> None:
        # гарантируем, что low < high
        if self.spin_low.value() >= self.spin_high.value():
            self.spin_high.setValue(self.spin_low.value() + 10)
        self.push_params_to_engine()

    def on_preset_change(self, idx: int) -> None:
        # Простые стартовые пресеты
        if idx == 1:  # Музыка
            self.slider_bass.setValue(8)
            self.slider_master.setValue(0)
            self.slider_ai.setValue(60)
            self.spin_low.setValue(30)
            self.spin_high.setValue(180)
        elif idx == 2:  # Фильмы
            self.slider_bass.setValue(6)
            self.slider_master.setValue(0)
            self.slider_ai.setValue(50)
            self.spin_low.setValue(25)
            self.spin_high.setValue(160)
        elif idx == 3:  # Игры
            self.slider_bass.setValue(10)
            self.slider_master.setValue(2)
            self.slider_ai.setValue(70)
            self.spin_low.setValue(40)
            self.spin_high.setValue(220)
        # Custom не трогаем
        self.push_params_to_engine()

    def push_params_to_engine(self) -> None:
        bass_db = float(self.slider_bass.value())
        master_db = float(self.slider_master.value())
        ai_sens = self.slider_ai.value() / 100.0
        ai_enabled = self.chk_ai.isChecked()
        bass_low = float(self.spin_low.value())
        bass_high = float(self.spin_high.value())

        self.engine.set_params(
            bass_gain_db=bass_db,
            master_gain_db=master_db,
            ai_enabled=ai_enabled,
            ai_sensitivity=ai_sens,
            bass_low_hz=bass_low,
            bass_high_hz=bass_high,
        )

    # ---------- Визуализация ----------

    def update_visuals(self) -> None:
        spectrum, _time_block = self.engine.get_visualization_data()

        if spectrum is not None:
            freqs, mag_db = spectrum
            if freqs.size and mag_db.size:
                self.curve_spectrum.setData(freqs, mag_db)
                self.update_eq_from_spectrum(freqs, mag_db)

    def update_eq_from_spectrum(self, freqs: np.ndarray, mag_db: np.ndarray) -> None:
        if freqs.size == 0:
            return
        values = []
        for f in self.bar_freqs:
            # берём небольшой диапазон вокруг частоты полосы
            low = f / 1.4
            high = f * 1.4
            mask = (freqs >= low) & (freqs <= high)
            if np.any(mask):
                values.append(float(np.mean(mag_db[mask])))
            else:
                values.append(-90.0)
        self.bar_values = np.array(values)
        # перерисовываем бары
        self.plot_eq.removeItem(self.eq_bars)
        self.eq_bars = pg.BarGraphItem(
            x=np.arange(len(self.bar_freqs)), height=self.bar_values, width=0.8
        )
        self.plot_eq.addItem(self.eq_bars)

    # ---------- Устройства ----------

    def populate_devices(self) -> None:
        """
        Заполняем список устройств под схему Virtual Cable:
        - Вход: все устройства с input-каналами (в т.ч. `CABLE Output`).
        - Выход: все устройства с output-каналами (колонки/наушники).
        """
        self.combo_in.clear()
        self.combo_out.clear()
        self.in_devices.clear()
        self.out_devices.clear()

        devices = sd.query_devices()
        default_in, default_out = sd.default.device

        # Входные устройства (Virtual Cable + микшеры/микрофоны)
        for idx, d in enumerate(devices):
            if d["max_input_channels"] > 0:
                name = d["name"]
                label = f"{idx}: {name}"
                # Подсветим Virtual Cable, если установлен
                if "cable" in name.lower():
                    label += "  [рекомендуется]"
                self.combo_in.addItem(label)
                self.in_devices.append(idx)

        # Выходные устройства (колонки/наушники)
        for idx, d in enumerate(devices):
            if d["max_output_channels"] > 0:
                name = d["name"]
                label = f"{idx}: {name}"
                self.combo_out.addItem(label)
                self.out_devices.append(idx)

        # По умолчанию: системные устройства или первые элементы.
        if default_in in self.in_devices:
            self.combo_in.setCurrentIndex(self.in_devices.index(default_in))
        elif self.in_devices:
            self.combo_in.setCurrentIndex(0)

        if default_out in self.out_devices:
            self.combo_out.setCurrentIndex(self.out_devices.index(default_out))
        elif self.out_devices:
            self.combo_out.setCurrentIndex(0)


def main() -> None:
    app = QtWidgets.QApplication(sys.argv)

    # современный тёмный стиль
    app.setStyle("Fusion")
    palette = QtGui.QPalette()
    palette.setColor(QtGui.QPalette.Window, QtGui.QColor(30, 30, 30))
    palette.setColor(QtGui.QPalette.WindowText, QtCore.Qt.white)
    palette.setColor(QtGui.QPalette.Base, QtGui.QColor(25, 25, 25))
    palette.setColor(QtGui.QPalette.AlternateBase, QtGui.QColor(45, 45, 45))
    palette.setColor(QtGui.QPalette.ToolTipBase, QtCore.Qt.white)
    palette.setColor(QtGui.QPalette.ToolTipText, QtCore.Qt.white)
    palette.setColor(QtGui.QPalette.Text, QtCore.Qt.white)
    palette.setColor(QtGui.QPalette.Button, QtGui.QColor(45, 45, 45))
    palette.setColor(QtGui.QPalette.ButtonText, QtCore.Qt.white)
    palette.setColor(QtGui.QPalette.BrightText, QtCore.Qt.red)
    palette.setColor(QtGui.QPalette.Highlight, QtGui.QColor(64, 128, 255))
    palette.setColor(QtGui.QPalette.HighlightedText, QtCore.Qt.white)
    app.setPalette(palette)

    pg.setConfigOptions(antialias=True)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()

