import threading
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import sounddevice as sd


@dataclass
class BassAiParams:
    bass_gain_db: float = 6.0
    master_gain_db: float = 0.0
    ai_enabled: bool = True
    ai_sensitivity: float = 0.5  # 0..1
    bass_low_hz: float = 20.0
    bass_high_hz: float = 200.0


class SimpleBassAi:
    """
    Лёгкая "ИИ"-модель для адаптивного усиления баса.
    Использует историю энергии в бас-диапазоне и стремится
    поддерживать комфортный уровень в соответствии с предпочтениями пользователя.
    """

    def __init__(self, sample_rate: int, params: BassAiParams) -> None:
        self.sample_rate = sample_rate
        self.params = params
        self._bass_ema = 0.0
        self._target_level = 0.1  # условная базовая цель по энергии
        self._lock = threading.Lock()

    def update_user_preference(self, user_bass_gain_db: float) -> None:
        """
        Обновление "предпочтения" пользователя — здесь мы просто
        сдвигаем целевой уровень баса в зависимости от текущего усиления.
        """
        with self._lock:
            self._target_level = 0.1 * 10 ** (user_bass_gain_db / 40.0)

    def compute_auto_gain_db(self, block: np.ndarray) -> float:
        """
        Оценка энергии в басовом диапазоне с помощью FFT и
        вычисление дополнительного авто-гейна в дБ.
        """
        if block.size == 0:
            return 0.0

        # моно-смешивание
        if block.ndim == 2 and block.shape[1] > 1:
            x = block.mean(axis=1)
        else:
            x = block.reshape(-1)

        n = len(x)
        # окно Хэннинга для снижения утечек
        window = np.hanning(n)
        spectrum = np.fft.rfft(x * window)
        mag = np.abs(spectrum)
        freqs = np.fft.rfftfreq(n, d=1.0 / self.sample_rate)

        mask = (freqs >= self.params.bass_low_hz) & (freqs <= self.params.bass_high_hz)
        if not np.any(mask):
            return 0.0

        bass_energy = float(np.mean(mag[mask]))

        # экспоненциальное сглаживание
        alpha = 0.05
        self._bass_ema = (1.0 - alpha) * self._bass_ema + alpha * bass_energy

        with self._lock:
            target = self._target_level

        if self._bass_ema <= 0.0:
            return 0.0

        # отношение к целевому уровню
        ratio = target / self._bass_ema
        # ограничиваем коэффициент
        ratio = np.clip(ratio, 0.5, 4.0)

        auto_gain_db = 20.0 * np.log10(ratio)
        # масштабируем "агрессивность" по чувствительности
        auto_gain_db *= float(self.params.ai_sensitivity)
        # ограничиваем разумным пределом
        auto_gain_db = float(np.clip(auto_gain_db, -6.0, 12.0))
        return auto_gain_db


class AudioEngine:
    """
    Ядро DSP:
    - захват системного аудио через WASAPI loopback (sounddevice)
    - анализ и усиление баса
    - защита от клиппинга
    """

    def __init__(self, sample_rate: int = 48000, block_size: int = 4096) -> None:
        # block_size 4096 даёт разрешение по частоте ~11.7 Гц при 48 кГц,
        # что позволяет осмысленно анализировать и усиливать бас вплоть до ~10 Гц.
        # Задержка вырастает до ~85 мс, но для музыки и фильмов это обычно приемлемо.
        self.sample_rate = sample_rate
        self.block_size = block_size

        self.params = BassAiParams()
        self._params_lock = threading.Lock()

        self.ai_model = SimpleBassAi(sample_rate=self.sample_rate, params=self.params)

        self._stream: Optional[sd.Stream] = None
        self._running = False

        # для визуализации
        self._last_spectrum: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._last_time_domain: Optional[np.ndarray] = None
        self._vis_lock = threading.Lock()

        # логирование пиков
        self._peak_log: list[float] = []
        self._peak_log_lock = threading.Lock()

    # ---------------- Публичный API ----------------

    def start(self, input_device: Optional[int] = None, output_device: Optional[int] = None) -> None:
        """
        Запуск захвата/обработки.

        Схема под Virtual Cable:
        - input_device  — обычно `CABLE Output` (2 in, 0 out) или другой виртуальный кабель.
        - output_device — реальные колонки / наушники (0 in, N out).
        """
        if self._running:
            return

        # базовые настройки
        sd.default.samplerate = self.sample_rate
        sd.default.blocksize = self.block_size

        # Полный дуплекс: input_device -> DSP -> output_device
        # Это идеально под Virtual Cable: вход = CABLE Output, выход = любые колонки.
        try:
            default_in, default_out = sd.default.device

            in_dev = int(input_device) if input_device is not None else int(default_in)
            out_dev = int(output_device) if output_device is not None else int(default_out)

            in_info = sd.query_devices(in_dev, "input")
            out_info = sd.query_devices(out_dev, "output")

            max_in = int(in_info["max_input_channels"])
            max_out = int(out_info["max_output_channels"])
            if max_in < 1 or max_out < 1:
                raise RuntimeError("Выбранные устройства не поддерживают нужные каналы.")

            channels = max(1, min(max_in, max_out, 2))

            self._stream = sd.Stream(
                samplerate=self.sample_rate,
                blocksize=self.block_size,
                dtype="float32",
                channels=channels,
                callback=self._callback,
                device=(in_dev, out_dev),
            )
        except Exception:
            # запасной вариант: пусть библиотека сама выберет устройства
            self._stream = sd.Stream(
                samplerate=self.sample_rate,
                blocksize=self.block_size,
                dtype="float32",
                channels=2,
                callback=self._callback,
            )
        self._stream.start()
        self._running = True

    def stop(self) -> None:
        if not self._running:
            return
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        self._running = False

    def set_params(
        self,
        *,
        bass_gain_db: Optional[float] = None,
        master_gain_db: Optional[float] = None,
        ai_enabled: Optional[bool] = None,
        ai_sensitivity: Optional[float] = None,
        bass_low_hz: Optional[float] = None,
        bass_high_hz: Optional[float] = None,
    ) -> None:
        with self._params_lock:
            if bass_gain_db is not None:
                self.params.bass_gain_db = float(bass_gain_db)
                self.ai_model.update_user_preference(self.params.bass_gain_db)
            if master_gain_db is not None:
                self.params.master_gain_db = float(master_gain_db)
            if ai_enabled is not None:
                self.params.ai_enabled = bool(ai_enabled)
            if ai_sensitivity is not None:
                self.params.ai_sensitivity = float(np.clip(ai_sensitivity, 0.0, 1.0))
            if bass_low_hz is not None:
                self.params.bass_low_hz = float(bass_low_hz)
            if bass_high_hz is not None:
                self.params.bass_high_hz = float(bass_high_hz)

    def get_visualization_data(self) -> Tuple[Optional[Tuple[np.ndarray, np.ndarray]], Optional[np.ndarray]]:
        """
        Возвращает (freqs, mag_db) и последний тайм‑домен блок для UI.
        """
        with self._vis_lock:
            return self._last_spectrum, self._last_time_domain

    def get_and_reset_peak_log(self) -> list[float]:
        with self._peak_log_lock:
            data = self._peak_log
            self._peak_log = []
        return data

    # ---------------- Внутренние методы ----------------

    def _callback(self, indata, outdata, frames, time, status) -> None:  # type: ignore[override]
        if status:
            # можно добавить логирование статуса при желании
            pass

        x = np.copy(indata)  # shape: (frames, channels)

        with self._params_lock:
            params = BassAiParams(
                bass_gain_db=self.params.bass_gain_db,
                master_gain_db=self.params.master_gain_db,
                ai_enabled=self.params.ai_enabled,
                ai_sensitivity=self.params.ai_sensitivity,
                bass_low_hz=self.params.bass_low_hz,
                bass_high_hz=self.params.bass_high_hz,
            )

        # вычисляем авто‑гейн
        auto_gain_db = 0.0
        if params.ai_enabled:
            auto_gain_db = self.ai_model.compute_auto_gain_db(x)

        # применяем бас-бустер в частотной области
        y = self._apply_bass_boost_fft(x, params, auto_gain_db)

        # мастер‑громкость
        master_gain_lin = 10 ** (params.master_gain_db / 20.0)
        y *= master_gain_lin

        # защита от клиппинга: soft limiter
        peak = float(np.max(np.abs(y))) if y.size else 0.0
        if peak > 0.99:
            # нормализуем и применяем лёгкий софт‑клип
            y /= peak + 1e-6
            y = np.tanh(2.0 * y)

        # логируем пик
        with self._peak_log_lock:
            self._peak_log.append(peak)

        # сохраняем данные для визуализации
        with self._vis_lock:
            self._last_time_domain = y.copy()
            freqs, mag_db = self._compute_spectrum_for_vis(y)
            self._last_spectrum = (freqs, mag_db)

        outdata[:] = y

    def _apply_bass_boost_fft(self, x: np.ndarray, params: BassAiParams, auto_gain_db: float) -> np.ndarray:
        if x.size == 0:
            return x

        # работаем поканально в частотной области
        y = np.zeros_like(x)
        num_channels = x.shape[1] if x.ndim == 2 else 1
        if num_channels == 1:
            x_ch = x.reshape(-1, 1)
        else:
            x_ch = x

        n = x_ch.shape[0]
        freqs = np.fft.rfftfreq(n, d=1.0 / self.sample_rate)
        bass_mask = (freqs >= params.bass_low_hz) & (freqs <= params.bass_high_hz)

        bass_gain_total_db = params.bass_gain_db + auto_gain_db
        bass_gain_lin = 10 ** (bass_gain_total_db / 20.0)

        for ch in range(num_channels):
            s = np.fft.rfft(x_ch[:, ch])
            s[bass_mask] *= bass_gain_lin
            y_ch = np.fft.irfft(s, n=n)
            y[:, ch] = y_ch

        return y

    def _compute_spectrum_for_vis(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if x.ndim == 2 and x.shape[1] > 1:
            sig = x.mean(axis=1)
        else:
            sig = x.reshape(-1)

        n = len(sig)
        if n == 0:
            return np.array([]), np.array([])

        window = np.hanning(n)
        spectrum = np.fft.rfft(sig * window)
        mag = np.abs(spectrum) + 1e-9
        freqs = np.fft.rfftfreq(n, d=1.0 / self.sample_rate)
        mag_db = 20.0 * np.log10(mag)
        return freqs, mag_db

