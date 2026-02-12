"""
ЗАДАНИЕ 3: МУЗЫКАЛЬНОЕ - АНАЛИЗ АККОРДА
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.signal import find_peaks
import os
import subprocess
import tempfile

os.makedirs('figures', exist_ok=True)

print("ЗАДАНИЕ 3: МУЗЫКАЛЬНОЕ - АНАЛИЗ АККОРДА")

# 1. ЗАГРУЗКА ФАЙЛА
filename = 'sound(5).mp3'

if not os.path.exists(filename):
    print(f"\nОШИБКА: Файл '{filename}' не найден!")
    exit(1)

print(f"\nФайл найден: {filename}")

# Конвертация MP3 в WAV через ffmpeg
print("Конвертация MP3 в WAV через ffmpeg...")

with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
    temp_wav = f.name

try:
    cmd = ['ffmpeg', '-i', filename,
           '-acodec', 'pcm_s16le',
           '-ar', '22050',
           '-ac', '1',
           '-y',
           temp_wav]

    subprocess.run(cmd, capture_output=True, check=True)

    samplerate, data = wavfile.read(temp_wav)
    data = data.astype(np.float32) / np.max(np.abs(data))

    print(f"  Успешно! Частота: {samplerate} Гц")
    print(f"  Длительность: {len(data) / samplerate:.2f} с")

finally:
    if os.path.exists(temp_wav):
        os.unlink(temp_wav)


# 2. ГРАФИК f(t)
t = np.arange(len(data)) / samplerate

t_show = t[:int(0.5 * samplerate)]
data_show = data[:int(0.5 * samplerate)]

plt.figure(figsize=(12, 4))
plt.plot(t_show, data_show, linewidth=0.6, color='blue')
plt.xlabel('Время, с', fontsize=12)
plt.ylabel('Амплитуда', fontsize=12)
plt.title(f'Сигнал аккорда f(t) - {filename}', fontsize=14)
plt.grid(alpha=0.3)
plt.xlim(0, 0.5)
plt.ylim(-1.1, 1.1)
plt.tight_layout()
plt.savefig('figures/task3_signal.png', dpi=150, bbox_inches='tight')
plt.show()

# 3. ЧИСЛЕННОЕ ИНТЕГРИРОВАНИЕ
print("ВЫЧИСЛЕНИЕ ФУРЬЕ-ОБРАЗА ЧИСЛЕННЫМ ИНТЕГРИРОВАНИЕМ")

# Берем первые 3 секунды для лучшего разрешения
duration = 3.0
n_samples = int(min(len(data), duration * samplerate))
t_short = t[:n_samples]
data_short = data[:n_samples]
print(f"Анализируем первые {n_samples / samplerate:.1f} с сигнала")

# Расширенный диапазон частот
f_min = 80
f_max = 1200
df = 1.0  # меньший шаг = лучшее разрешение

freqs = np.arange(f_min, f_max, df)
spectrum = np.zeros(len(freqs), dtype=complex)

dt = t_short[1] - t_short[0]

print(f"Диапазон частот: {f_min}-{f_max} Гц, шаг {df} Гц")
print(f"Количество частот: {len(freqs)}")
print("\nИнтегрирование...")

for i, nu in enumerate(freqs):
    if i % 200 == 0:
        print(f"  Прогресс: {i}/{len(freqs)} ({i / len(freqs) * 100:.1f}%)")

    kernel = np.exp(-1j * 2 * np.pi * nu * t_short)
    spectrum[i] = np.trapezoid(data_short * kernel, dx=dt)

print(f"  Готово!")

magnitude = np.abs(spectrum)
magnitude_norm = magnitude / np.max(magnitude)

# 4. ГРАФИК СПЕКТРА
plt.figure(figsize=(12, 5))
plt.plot(freqs, magnitude_norm, linewidth=1, color='red')
plt.xlabel('Частота, Гц', fontsize=12)
plt.ylabel('|f̂(ν)| (нормированный)', fontsize=12)
plt.title('Модуль Фурье-образа', fontsize=14)
plt.grid(alpha=0.3)
plt.xlim(f_min, f_max)
plt.ylim(0, 1.1)
plt.tight_layout()
plt.savefig('figures/task3_spectrum_full.png', dpi=150, bbox_inches='tight')
plt.show()


# 5. ПОИСК ПИКОВ
print("ПОИСК ОСНОВНЫХ ЧАСТОТ")

# Настройки для лучшего обнаружения
peaks, properties = find_peaks(magnitude_norm,
                               height=0.05,  # ниже порог
                               distance=15,  # меньше расстояние
                               prominence=0.02,  # ниже значимость
                               width=1)  # минимальная ширина

peak_freqs = freqs[peaks]
peak_heights = magnitude_norm[peaks]

# Сортируем по убыванию амплитуды
sorted_idx = np.argsort(peak_heights)[::-1]
peak_freqs_sorted = peak_freqs[sorted_idx]
peak_heights_sorted = peak_heights[sorted_idx]

print(f"\nНайдено {len(peak_freqs_sorted)} пиков")


# 6. ПРЕОБРАЗОВАНИЕ ЧАСТОТ В НОТЫ
def freq_to_note(freq):
    """Преобразование частоты в ноту"""
    if freq <= 0:
        return "---"

    A4 = 440.0
    C0 = A4 * (2 ** (-4.75))
    n = 12 * np.log2(freq / C0)
    n = int(round(n))

    notes = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
    octave = n // 12
    note_idx = n % 12

    return f"{notes[note_idx]}{octave}"


# Стандартные частоты
note_freqs = {
    'C4': 261.63, 'C#4': 277.18, 'D4': 293.66, 'D#4': 311.13, 'E4': 329.63,
    'F4': 349.23, 'F#4': 369.99, 'G4': 392.00, 'G#4': 415.30, 'A4': 440.00,
    'A#4': 466.16, 'B4': 493.88, 'C5': 523.25, 'C#5': 554.37, 'D5': 587.33,
    'D#5': 622.25, 'E5': 659.25, 'F5': 698.46, 'F#5': 739.99, 'G5': 783.99,
    'G#5': 830.61, 'A5': 880.00, 'A#5': 932.33, 'B5': 987.77
}

print("ОСНОВНЫЕ ЧАСТОТЫ И НОТЫ:")
print(f"{'№':3} | {'Частота, Гц':10} | {'Амплитуда':9} | {'Нота':6} | {'Стандарт':8} | {'Отклонение':9}")
print("-" * 70)

top_notes = []
top_freqs = []

for i in range(min(15, len(peak_freqs_sorted))):
    freq = peak_freqs_sorted[i]
    amp = peak_heights_sorted[i]
    note = freq_to_note(freq)
    top_notes.append(note)
    top_freqs.append(freq)

    closest_note = min(note_freqs.items(), key=lambda x: abs(x[1] - freq))
    deviation = abs(freq - closest_note[1]) / closest_note[1] * 100

    print(f"{i + 1:3} | {freq:10.1f} | {amp:9.4f} | {note:6} | {closest_note[0]:8} | {deviation:7.2f}%")


# 7. ДЕТАЛЬНЫЙ ГРАФИК С НОТАМИ
plt.figure(figsize=(14, 8))

# Спектр 80-1200 Гц
plt.subplot(2, 1, 1)
plt.plot(freqs, magnitude_norm, linewidth=1, color='red')
plt.xlabel('Частота, Гц', fontsize=12)
plt.ylabel('|f̂(ν)|', fontsize=12)
plt.title('Полный спектр аккорда (80-1200 Гц)', fontsize=14)
plt.grid(alpha=0.3)
plt.xlim(80, 1200)
plt.ylim(0, 1.1)

# Отмечаем найденные пики
plt.plot(peak_freqs_sorted[:10], peak_heights_sorted[:10], 'o',
         color='blue', markersize=6, label='Обнаруженные пики')
plt.legend()

# Детальный спектр 200-600 Гц с подписями
plt.subplot(2, 1, 2)
plt.plot(freqs, magnitude_norm, linewidth=1.5, color='red')
plt.xlabel('Частота, Гц', fontsize=12)
plt.ylabel('|f̂(ν)|', fontsize=12)
plt.title('Детальный спектр с идентифицированными нотами', fontsize=14)
plt.grid(alpha=0.3)
plt.xlim(200, 600)
plt.ylim(0, 1.1)

# Подписываем все значимые пики в этом диапазоне
for i in range(min(10, len(peak_freqs_sorted))):
    freq = peak_freqs_sorted[i]
    amp = peak_heights_sorted[i]

    if 200 <= freq <= 600:  # только интересующий диапазон
        note = freq_to_note(freq)

        plt.plot(freq, amp, 'o', color='blue', markersize=8)
        plt.annotate(f'{note}\n{freq:.0f} Гц',
                     xy=(freq, amp),
                     xytext=(freq + 20, amp + 0.1),
                     fontsize=10,
                     bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.8),
                     arrowprops=dict(arrowstyle='->', color='black', linewidth=1.5))

plt.tight_layout()
plt.savefig('figures/task3_spectrum_detailed.png', dpi=150, bbox_inches='tight')
plt.show()


# 8. ОПРЕДЕЛЕНИЕ АККОРДА
def identify_chord(notes):
    """Определение аккорда по первым 3-4 нотам"""
    note_names = [n[:-1] for n in notes[:4] if len(n) > 1]

    chords = {
        'C-dur (до мажор)': {'C', 'E', 'G'},
        'G-dur (соль мажор)': {'G', 'B', 'D'},
        'D-dur (ре мажор)': {'D', 'F#', 'A'},
        'A-dur (ля мажор)': {'A', 'C#', 'E'},
        'E-dur (ми мажор)': {'E', 'G#', 'B'},
        'F-dur (фа мажор)': {'F', 'A', 'C'},
        'A-minor (ля минор)': {'A', 'C', 'E'},
        'E-minor (ми минор)': {'E', 'G', 'B'},
        'D-minor (ре минор)': {'D', 'F', 'A'},
    }

    # Проверяем мажорные аккорды
    for chord_name, chord_notes in chords.items():
        if chord_notes.issubset(set(note_names[:3])):
            return chord_name

    return "Не удалось определить"


print("АНАЛИЗ АККОРДА:")
print(f"\nФайл: {filename}")
print(f"Основные ноты: {', '.join(top_notes[:6])}")
print(f"Первые 3 ноты: {', '.join(top_notes[:3])}")
print(f"Определенный аккорд: {identify_chord(top_notes)}")

# Проверяем возможные аккорды вручную
print("\nВозможные аккорды на основе найденных нот:")
if 'A' in [n[:-1] for n in top_notes[:3]] and 'D' in [n[:-1] for n in top_notes[:3]]:
    print("  - Возможно, это D-dur (D, F#, A) или A-dur (A, C#, E)")
    print("  - Для точного определения нужна нота F# или C#")


# 9. СОХРАНЕНИЕ РЕЗУЛЬТАТОВ
with open('figures/task3_results.txt', 'w', encoding='utf-8') as f:
    f.write("=" * 70 + "\n")
    f.write("ЛАБОРАТОРНАЯ РАБОТА №2: ЗАДАНИЕ 3\n")
    f.write("=" * 70 + "\n\n")
    f.write(f"Файл: {filename}\n")
    f.write(f"Частота дискретизации: {samplerate} Гц\n")
    f.write(f"Длительность: {len(data) / samplerate:.2f} с\n")
    f.write(f"Анализируемый участок: первые {duration} с\n")
    f.write(f"Метод: численное интегрирование (trapezoid)\n")
    f.write(f"Диапазон частот: {f_min}-{f_max} Гц, шаг {df} Гц\n\n")

    f.write("ОСНОВНЫЕ ЧАСТОТЫ И НОТЫ:\n")
    f.write("-" * 70 + "\n")
    f.write(f"{'№':3} | {'Частота, Гц':12} | {'Амплитуда':10} | {'Нота':8} | {'Стандарт':8} | {'Отклонение':10}\n")
    f.write("-" * 70 + "\n")

    for i in range(min(15, len(peak_freqs_sorted))):
        freq = peak_freqs_sorted[i]
        amp = peak_heights_sorted[i]
        note = freq_to_note(freq)
        closest_note = min(note_freqs.items(), key=lambda x: abs(x[1] - freq))
        deviation = abs(freq - closest_note[1]) / closest_note[1] * 100
        f.write(f"{i + 1:3} | {freq:12.1f} | {amp:10.4f} | {note:8} | {closest_note[0]:8} | {deviation:9.2f}%\n")

    f.write("\n" + "-" * 70 + "\n")
    f.write(f"АККОРД: {identify_chord(top_notes)}\n")
    f.write(f"НОТЫ: {', '.join(top_notes[:6])}\n")
    f.write("=" * 70 + "\n")

print(f"\nРезультаты сохранены в: figures/task3_results.txt")
print("РАБОТА ЗАВЕРШЕНА")