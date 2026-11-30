#!/usr/bin/env python3
"""
speech_reconstructor_v11.py
Четкая артикуляция: Узкие пики + Контрастные форманты + Пост-фильтрация.
"""

import numpy as np
import librosa
import soundfile as sf
import argparse
import sys
import os
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

# ============================================================
# ПАРАМЕТРЫ
# ============================================================
N_FFT = 2048
HOP_LENGTH = 512
WIN_LENGTH = 2048
LPC_ORDER = 14      # Баланс между гладкостью и детализацией

MIN_F0 = 60
MAX_F0 = 400
MAX_SYNTH_FREQ = 5000

GATE_THRESHOLD_DB = -40  
NUM_ITERATIONS_GL = 40 # Меньше итераций для узких пиков (быстрее сходится)

def estimate_f0_robust(y, sr):
    """Оценка F0."""
    try:
        f0, voiced_flag, voiced_probs = librosa.pyin(
            y, sr=sr, fmin=MIN_F0, fmax=MAX_F0,
            frame_length=N_FFT, hop_length=HOP_LENGTH
        )
        f0_clean = np.copy(f0)
        f0_clean[voiced_probs < 0.5] = np.nan 
        f0_clean[~voiced_flag] = np.nan
        
        indices = np.arange(len(f0_clean))
        mask = ~np.isnan(f0_clean)
        if np.sum(mask) > 0:
            f0_clean = np.interp(indices, indices[mask], f0_clean[mask])
        else:
            f0_clean[:] = np.nan
        return f0_clean
    except Exception as e:
        print(f"[!] F0 error: {e}")
        return np.full(len(np.arange(0, len(y), HOP_LENGTH)), np.nan)

def get_dynamic_envelope(mag_frame, n_fft, lpc_order):
    """
    Получает огибающую с акцентом на динамику.
    Меньше сглаживания, чтобы сохранить движение формант.
    """
    log_mag = np.log(np.maximum(mag_frame, 1e-10))
    cepstrum = np.fft.irfft(log_mag, n=n_fft)
    
    lifter = np.zeros(n_fft)
    lifter[:lpc_order+1] = 1.0
    lifter[-(lpc_order):] = 1.0 
    
    filtered_cep = cepstrum * lifter
    env_log = np.fft.rfft(filtered_cep).real
    env = np.exp(env_log)
    
    # Минимальное сглаживание только для удаления цифрового шума
    env_smooth = gaussian_filter1d(env, sigma=2) 
    
    max_env = np.max(env_smooth)
    return env_smooth / max_env if max_env > 0 else env_smooth

def spectral_sharpening(mag_spectrum, alpha=1.5):
    """
    Пост-обработка: подчеркивает пики и давит впадины.
    mag_spectrum: 2D массив [bins, frames]
    alpha: сила эффекта (>1 усиливает контраст)
    """
    # Нормализуем каждый кадр к [0, 1]
    max_vals = np.max(mag_spectrum, axis=0, keepdims=True)
    max_vals[max_vals < 1e-10] = 1e-10
    norm_mag = mag_spectrum / max_vals
    
    # Возводим в степень (контраст)
    sharpened = norm_mag ** alpha
    
    # Возвращаем масштаб
    return sharpened * max_vals

def reconstruct_v11(mag_damaged, f0_traj, sr, n_fft):
    """
    Синтез с узкими пиками и контрастными формантами.
    """
    num_bins = n_fft // 2 + 1
    num_frames = mag_damaged.shape[1]
    synth_bin = int(MAX_SYNTH_FREQ * n_fft / sr)
    
    frame_energy_db = 10 * np.log10(np.mean(mag_damaged**2, axis=0) + 1e-10)
    max_energy_db = np.max(frame_energy_db)
    gate_threshold = max_energy_db + GATE_THRESHOLD_DB
    
    # Сглаживание энергии во времени для плавности
    frame_energy_db_smooth = gaussian_filter1d(frame_energy_db, sigma=2)
    
    mag_new = np.zeros((num_bins, num_frames), dtype=np.float32)
    
    print("[*] Синтез V11: Узкие пики + Контраст...")
    
    for t in range(num_frames):
        current_f0 = f0_traj[t]
        current_energy_db = frame_energy_db_smooth[t]
        
        if current_energy_db < gate_threshold or np.isnan(current_f0) or current_f0 < MIN_F0:
            continue 
            
        # Получаем динамическую огибающую
        formant_shape = get_dynamic_envelope(mag_damaged[:, t], n_fft, LPC_ORDER)
        
        target_mag = np.zeros(num_bins)
        
        gain = 10 ** ((current_energy_db - max_energy_db) / 20.0)
        # Умеренный буст тихих кадров
        gain_boosted = gain ** 0.7 
        
        h = 1
        while True:
            freq = h * current_f0
            if freq >= MAX_SYNTH_FREQ: break
            
            bin_idx = int(np.round(freq * n_fft / sr))
            
            # Тилт: легкий спад к верху, но не сильный
            tilt = 1.0 / (1.0 + (freq / 4000.0)**1.2)
            
            # КОНТРАСТНАЯ ФОРМУЛА:
            # shape ** 1.5 делает пики острее, впадины глубже
            formant_weight = formant_shape[bin_idx] ** 1.5
            
            amp = gain_boosted * tilt * formant_weight
            
            # УЗКИЙ ПИК (width=1.2)
            # Это дает чистую фазу и меньше шума
            width = 1.2
            for offset in range(-3, 4):
                idx = bin_idx + offset
                if 0 <= idx < synth_bin:
                    factor = np.exp(-(offset**2) / (2 * width**2))
                    val = amp * factor
                    if val > target_mag[idx]:
                        target_mag[idx] = val
            h += 1
            
        mag_new[:synth_bin, t] = target_mag[:synth_bin]

    # ПОСТ-ФИЛЬТРАЦИЯ: Подчеркиваем артикуляцию
    print("[*] Применение спектрального sharpening...")
    mag_new = spectral_sharpening(mag_new, alpha=1.8)
    
    return mag_new

def griffin_lim(magnitude, n_iter=40, n_fft=2048, hop_length=512, win_length=2048):
    print(f"[*] Griffin-Lim ({n_iter} iter)...")
    angles = np.exp(2j * np.pi * np.random.rand(*magnitude.shape))
    
    for i in range(n_iter):
        if i % 10 == 0: print(f"    Iter {i+1}/{n_iter}")
        inv = librosa.istft(magnitude * angles, hop_length=hop_length, win_length=win_length)
        reb = librosa.stft(inv, n_fft=n_fft, hop_length=hop_length, win_length=win_length)
        abs_reb = np.abs(reb)
        abs_reb[abs_reb < 1e-10] = 1e-10
        angles = reb / abs_reb
        
    return librosa.istft(magnitude * angles, hop_length=hop_length, win_length=win_length)


def process_restoration(damaged_path, output_path):
    print(f"[*] Загрузка: {damaged_path}")
    y_dam, sr = librosa.load(damaged_path, sr=None, mono=True)
    
    print("[1/3] Оценка F0...")
    f0_traj = estimate_f0_robust(y_dam, sr)
    
    print("[2/3] Анализ...")
    S_dam = librosa.stft(y_dam, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=WIN_LENGTH)
    mag_dam = np.abs(S_dam)
    
    print("[3/3] Реконструкция V11...")
    mag_new = reconstruct_v11(mag_dam, f0_traj, sr, N_FFT)
    
    y_out = griffin_lim(mag_new, n_iter=NUM_ITERATIONS_GL, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=WIN_LENGTH)
    
    max_val = np.max(np.abs(y_out))
    if max_val > 0: y_out = y_out / max_val * 0.95
    
    sf.write(output_path, y_out, sr)
    print(f"[✓] Сохранено: {output_path}")
    
    try:
        fig, axes = plt.subplots(2, 1, figsize=(14, 8))
        db_dam = librosa.amplitude_to_db(mag_dam, ref=np.max)
        librosa.display.specshow(db_dam, sr=sr, hop_length=HOP_LENGTH, x_axis='time', y_axis='hz', ax=axes[0], cmap='magma')
        axes[0].set_title('DAMAGED')
        
        S_out = np.abs(librosa.stft(y_out, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=WIN_LENGTH))
        db_out = librosa.amplitude_to_db(S_out, ref=np.max)
        librosa.display.specshow(db_out, sr=sr, hop_length=HOP_LENGTH, x_axis='time', y_axis='hz', ax=axes[1], cmap='viridis')
        axes[1].set_title('RESTORED (V11 Sharp Formants)')
        plt.tight_layout()
        plt.savefig(output_path.replace('.wav', '_v11_check.png'), dpi=100)
        plt.close()
        print("    График сохранен.")
    except Exception as e:
        print(f"[!] Plot error: {e}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Reconstructor V11: Sharp Formants')
    parser.add_argument('input', help='Поврежденный файл')
    parser.add_argument('output', help='Выходной файл')
    args = parser.parse_args()
    
    if not os.path.exists(args.input):
        print("Ошибка: Файл не найден.")
        sys.exit(1)
        
    process_restoration(args.input, args.output)