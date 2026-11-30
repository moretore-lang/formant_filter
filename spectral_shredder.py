#!/usr/bin/env python3
"""
spectral_shredder.py
Формантный фильтр: удаление доминирующих гармоник из каждого формантного пика.

Алгоритм:
1. STFT — разбиваем трек на перекрывающиеся окна
2. LPC — находим формантные пики через линейное предсказание
3. Обнуление — в каждом формантном диапазоне удаляем самые мощные гармоники
4. ISTFT — собираем спектр обратно в WAV

Зависимости: pip install numpy scipy librosa soundfile matplotlib
"""

import numpy as np
import librosa
import soundfile as sf
from scipy.ndimage import maximum_filter1d, minimum_filter1d
import argparse
import sys
import os
import matplotlib.pyplot as plt


# ============================================================
# Шаг 1: STFT параметры (Настройки для "разрушения")
# ============================================================
N_FFT = 512           # Низкое разрешение по частоте
HOP_LENGTH = 384      # Перекрытие ~25% (вызывает артефакты стыков)
WIN_LENGTH = 512      # Длина окна анализа


# ============================================================
# Шаг 2: LPC — Линейное предсказание для поиска формант
# ============================================================
LPC_ORDER = 24        # Порядок LPC (увеличен для лучшего разрешения формант)


# ============================================================
# Шаг 3: Параметры удаления гармоник (Агрессивный режим)
# ============================================================
NUM_HARMONICS = 8           # Удаляем 8 гармоник в каждой зоне
NUM_FORMANTS = 8            # Ищем 8 формантных пиков
BIN_NEIGHBORHOOD = 5        # Затираем ±5 бинов вокруг пика
MIN_FORMANT_FREQ = 50       # Начинаем с 50 Гц
MAX_FORMANT_FREQ = 12000    # Заканчиваем на 12 кГц
GAIN_REDUCTION_DB = -60     # Ослабление -60 дБ (почти полное удаление)


def compute_lpc_envelope(signal_frame, sr, n_fft, lpc_order):
    """
    Вычисляет огибающую спектра методом LPC (Linear Predictive Coding).
    """
    # Предварительная эмфаза
    emphasized = np.append(signal_frame[0],
                           signal_frame[1:] - 0.97 * signal_frame[:-1])

    # Автокорреляция
    n = len(emphasized)
    autocorr = np.correlate(emphasized, emphasized, mode='full')
    autocorr = autocorr[n-1:]

    # Левинсон-Дурбин
    lpc_coeffs = levinson_durbin(autocorr, lpc_order)

    # Спектральная огибающая
    w = np.fft.rfftfreq(n_fft) * 2 * np.pi
    A = np.zeros(len(w), dtype=complex)
    for i, coeff in enumerate(lpc_coeffs):
        A += coeff * np.exp(-1j * w * i)

    envelope = 1.0 / (np.abs(A) + 1e-10)
    envelope = envelope / (np.max(envelope) + 1e-10)

    return envelope


def levinson_durbin(autocorr, order):
    """
    Алгоритм Левинсона-Дурбина.
    """
    r = autocorr[:order + 1]
    if r[0] == 0:
        return np.ones(order + 1)

    a = np.zeros(order + 1)
    a[0] = 1.0
    e = r[0]

    for i in range(1, order + 1):
        acc = 0.0
        for j in range(1, i):
            acc += a[j] * r[i - j]

        k = -(r[i] + acc) / (e + 1e-20)

        a_new = a.copy()
        for j in range(1, i):
            a_new[j] = a[j] + k * a[i - j]
        a_new[i] = k
        a = a_new

        e = e * (1 - k * k)
        if e <= 0:
            break

    return a


def find_formant_peaks(envelope, sr, n_fft, num_formants=4,
                       min_freq=80, max_freq=8000):
    """
    Находит пики формант в спектральной огибающей.
    """
    freqs = np.fft.rfftfreq(n_fft, d=1.0/sr)
    mask = (freqs >= min_freq) & (freqs <= max_freq)
    valid_indices = np.where(mask)[0]

    if len(valid_indices) == 0:
        return []

    env_valid = envelope[valid_indices]

    # Сглаживание
    smooth_width = max(5, len(env_valid) // 50)
    smoothed = minimum_filter1d(
        maximum_filter1d(env_valid, size=smooth_width),
        size=smooth_width
    )

    # Поиск локальных максимумов
    peaks = []
    for i in range(1, len(smoothed) - 1):
        if smoothed[i] > smoothed[i-1] and smoothed[i] > smoothed[i+1]:
            peaks.append((smoothed[i], valid_indices[i]))

    # Топ-N по амплитуде
    peaks.sort(key=lambda x: x[0], reverse=True)
    formant_bins = [p[1] for p in peaks[:num_formants]]
    formant_bins.sort()

    return formant_bins


def find_harmonics_in_formant_region(spectrum_mag, formant_bin,
                                      n_fft, num_harmonics=3,
                                      neighborhood=2):
    """
    Находит N самых мощных гармоник в окрестности формантного пика.
    """
    search_width = max(20, int(formant_bin * 0.15))
    low = max(1, formant_bin - search_width)
    high = min(len(spectrum_mag) - 1, formant_bin + search_width)

    region = spectrum_mag[low:high]
    if len(region) == 0:
        return []

    # Поиск пиков
    peaks = []
    for i in range(1, len(region) - 1):
        if region[i] > region[i-1] and region[i] > region[i+1]:
            peaks.append((region[i], low + i))

    # Если пиков мало, берем просто максимумы
    if len(peaks) < num_harmonics:
        sorted_indices = np.argsort(region)[::-1]
        for idx in sorted_indices:
            bin_idx = low + idx
            if bin_idx not in [p[1] for p in peaks]:
                peaks.append((region[idx], bin_idx))
            if len(peaks) >= num_harmonics * 2:
                break

    peaks.sort(key=lambda x: x[0], reverse=True)
    top_peaks = peaks[:num_harmonics]

    harmonic_bins = []
    for _, peak_bin in top_peaks:
        for offset in range(-neighborhood, neighborhood + 1):
            bin_idx = peak_bin + offset
            if 0 <= bin_idx < len(spectrum_mag):
                harmonic_bins.append(bin_idx)

    return harmonic_bins


def plot_spectrograms(magnitude_original, magnitude_processed, sr, n_fft, hop_length, output_path=None):
    """
    Строит графики спектрограмм до и после обработки.
    """
    print("\n[+] Генерация графиков спектрограмм...")
    
    mag_orig_db = librosa.amplitude_to_db(magnitude_original, ref=np.max)
    mag_proc_db = librosa.amplitude_to_db(magnitude_processed, ref=np.max)
    
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    
    im1 = librosa.display.specshow(
        mag_orig_db, sr=sr, hop_length=hop_length, x_axis='time', y_axis='hz',
        ax=axes[0], cmap='viridis'
    )
    axes[0].set_title('Исходный спектр', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Частота (Гц)', fontsize=11)
    plt.colorbar(im1, ax=axes[0], format='%+2.0f dB')
    
    im2 = librosa.display.specshow(
        mag_proc_db, sr=sr, hop_length=hop_length, x_axis='time', y_axis='hz',
        ax=axes[1], cmap='viridis'
    )
    axes[1].set_title('Обработанный спектр (после удаления гармоник)', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Время (сек)', fontsize=11)
    axes[1].set_ylabel('Частота (Гц)', fontsize=11)
    plt.colorbar(im2, ax=axes[1], format='%+2.0f dB')
    
    plt.tight_layout()
    
    if output_path:
        plot_path = output_path.replace('.wav', '_spectrogram.png')
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        print(f"    График сохранён: {plot_path}")
    else:
        plt.show()
    
    plt.close()


def plot_spectrum_comparison(y_original, y_processed, sr, n_fft, output_path=None):
    """
    Строит сравнение средних спектров.
    """
    print("[+] Генерация сравнения средних спектров...")
    
    S_orig = np.abs(librosa.stft(y_original, n_fft=n_fft))
    S_proc = np.abs(librosa.stft(y_processed, n_fft=n_fft))
    
    mean_orig = np.mean(S_orig, axis=1)
    mean_proc = np.mean(S_proc, axis=1)
    
    mean_orig_db = librosa.amplitude_to_db(mean_orig, ref=np.max)
    mean_proc_db = librosa.amplitude_to_db(mean_proc, ref=np.max)
    
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    
    fig, ax = plt.subplots(figsize=(14, 6))
    
    ax.plot(freqs, mean_orig_db, label='Исходный спектр', linewidth=1.5, alpha=0.7)
    ax.plot(freqs, mean_proc_db, label='Обработанный спектр', linewidth=1.5, alpha=0.7)
    
    ax.set_title('Сравнение средних спектров', fontsize=14, fontweight='bold')
    ax.set_xlabel('Частота (Гц)', fontsize=11)
    ax.set_ylabel('Амплитуда (дБ)', fontsize=11)
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, min(sr/2, 8000))
    
    plt.tight_layout()
    
    if output_path:
        plot_path = output_path.replace('.wav', '_spectrum_comparison.png')
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        print(f"    Сравнение спектров сохранено: {plot_path}")
    else:
        plt.show()
    
    plt.close()


def process_audio(input_path, output_path,
                  n_fft=N_FFT, hop_length=HOP_LENGTH,
                  lpc_order=LPC_ORDER,
                  num_harmonics=NUM_HARMONICS,
                  num_formants=NUM_FORMANTS,
                  bin_neighborhood=BIN_NEIGHBORHOOD,
                  gain_reduction_db=GAIN_REDUCTION_DB,
                  min_freq=MIN_FORMANT_FREQ,
                  max_freq=MAX_FORMANT_FREQ,
                  visualize=True):
    """
    Основная функция обработки аудио.
    """
    print(f"[*] Загрузка аудио: {input_path}")

    y, sr = librosa.load(input_path, sr=None, mono=True)
    duration = len(y) / sr
    print(f"    Частота дискретизации: {sr} Гц")
    print(f"    Длительность: {duration:.2f} сек")
    print(f"    Отсчётов: {len(y)}")

    # Шаг 1: STFT
    print("\n[1/4] STFT — кратковременное преобразование Фурье...")
    S = librosa.stft(y, n_fft=n_fft, hop_length=hop_length,
                     win_length=n_fft, window='hann')
    magnitude_original = np.abs(S).copy()
    phase = np.angle(S)
    num_frames = S.shape[1]
    num_bins = S.shape[0]
    print(f"    Размер спектрограммы: {num_bins} бинов × {num_frames} кадров")

    gain_factor = 10 ** (gain_reduction_db / 20.0)

    # Шаг 2: Подготовка кадров для LPC
    print(f"\n[2/4] LPC — поиск формант (порядок {lpc_order})...")
    frames = librosa.util.frame(y, frame_length=n_fft, hop_length=hop_length)

    # Шаг 3: Обнуление гармоник
    print(f"\n[3/4] Удаление {num_harmonics} гармоник из {num_formants} формант...")

    total_removed = 0

    for frame_idx in range(min(num_frames, frames.shape[1])):
        signal_frame = frames[:, frame_idx]

        frame_energy = np.sum(signal_frame ** 2)
        if frame_energy < 1e-8:
            continue

        envelope = compute_lpc_envelope(signal_frame, sr, n_fft, lpc_order)

        formant_bins = find_formant_peaks(
            envelope, sr, n_fft,
            num_formants=num_formants,
            min_freq=min_freq,
            max_freq=max_freq
        )

        for fbin in formant_bins:
            harmonic_bins = find_harmonics_in_formant_region(
                magnitude_original[:, frame_idx], fbin, n_fft,
                num_harmonics=num_harmonics,
                neighborhood=bin_neighborhood
            )

            for hbin in harmonic_bins:
                magnitude_original[hbin, frame_idx] *= gain_factor
                total_removed += 1

    print(f"    Обработано бинов: {total_removed}")

    # Шаг 4: ISTFT
    print(f"\n[4/4] ISTFT — сборка спектра в WAV...")

    S_processed = magnitude_original * np.exp(1j * phase)

    y_processed = librosa.istft(S_processed, hop_length=hop_length,
                                 win_length=n_fft, window='hann',
                                 length=len(y))

    max_val = np.max(np.abs(y_processed))
    if max_val > 0:
        y_processed = y_processed / max_val * 0.95

    sf.write(output_path, y_processed, sr)
    print(f"\n[✓] Готово! Файл сохранён: {output_path}")
    print(f"    Размер выходного файла: {os.path.getsize(output_path) / 1024:.1f} КБ")

    # Визуализация
    if visualize:
        try:
            plot_spectrograms(
                np.abs(S),
                magnitude_original,
                sr, n_fft, hop_length, output_path
            )
            
            plot_spectrum_comparison(
                y, y_processed, sr, n_fft, output_path
            )
        except Exception as e:
            print(f"\n[!] Ошибка при построении графиков: {e}")
            print("    Убедитесь, что установлен matplotlib")


def main():
    parser = argparse.ArgumentParser(
        description='Spectral Shredder: Удаление доминирующих гармоник',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument('input', help='Путь к входному WAV файлу')
    parser.add_argument('output', help='Путь к выходному WAV файлу')

    parser.add_argument('--n-fft', type=int, default=N_FFT)
    parser.add_argument('--hop-length', type=int, default=HOP_LENGTH)
    parser.add_argument('--lpc-order', type=int, default=LPC_ORDER)
    parser.add_argument('--num-harmonics', type=int, default=NUM_HARMONICS)
    parser.add_argument('--num-formants', type=int, default=NUM_FORMANTS)
    parser.add_argument('--bin-neighborhood', type=int, default=BIN_NEIGHBORHOOD)
    parser.add_argument('--gain-db', type=float, default=GAIN_REDUCTION_DB)
    parser.add_argument('--min-freq', type=int, default=MIN_FORMANT_FREQ)
    parser.add_argument('--max-freq', type=int, default=MAX_FORMANT_FREQ)
    parser.add_argument('--no-visualize', action='store_true')

    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"[!] Ошибка: файл '{args.input}' не найден.")
        sys.exit(1)

    process_audio(
        input_path=args.input,
        output_path=args.output,
        n_fft=args.n_fft,
        hop_length=args.hop_length,
        lpc_order=args.lpc_order,
        num_harmonics=args.num_harmonics,
        num_formants=args.num_formants,
        bin_neighborhood=args.bin_neighborhood,
        gain_reduction_db=args.gain_db,
        min_freq=args.min_freq,
        max_freq=args.max_freq,
        visualize=not args.no_visualize
    )


if __name__ == '__main__':
    main()