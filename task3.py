"""
Задание 3: анализ музыкального аккорда через преобразование Фурье
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.signal import find_peaks
import os
import subprocess
import tempfile

os.makedirs('figures', exist_ok=True)

print("Задание 3: анализ музыкального аккорда")
print("=" * 60)


# Загрузка аудиофайла
filename = 'sound(5).mp3'

if not os.path.exists(filename):
    print(f"\nОшибка: файл '{filename}' не найден")
    exit(1)

print(f"\nАнализируем файл: {filename}")

# Конвертация MP3 в WAV (требуется ffmpeg)
print("Конвертация в WAV...")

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

    print(f"Частота дискретизации: {samplerate} Гц")
    print(f"Длительность: {len(data) / samplerate:.2f} с")

finally:
    if os.path.exists(temp_wav):
        os.unlink(temp_wav)


# График временного сигнала (первые 0.5 с)
t = np.arange(len(data)) / samplerate
t_show = t[:int(0.5 * samplerate)]
data_show = data[:int(0.5 * samplerate)]

plt.figure(figsize=(12, 4))
plt.plot(t_show, data_show, linewidth=0.6, color='blue')
plt.xlabel('Время, с')
plt.ylabel('Амплитуда')
plt.title('Сигнал аккорда f(t)')
plt.grid(alpha=0.3)
plt.xlim(0, 0.5)
plt.ylim(-1.1, 1.1)
plt.tight_layout()
plt.savefig('figures/task3_signal.png', dpi=150, bbox_inches='tight')
plt.show()


# Численное вычисление Фурье-образа методом трапеций
print("\nВычисление спектра численным интегрированием...")

# Берём первые 3 секунды для лучшего частотного разрешения
duration = 3.0
n_samples = int(min(len(data), duration * samplerate))
t_short = t[:n_samples]
data_short = data[:n_samples]
print(f"Анализируем {n_samples / samplerate:.1f} с сигнала")

# Диапазон частот для поиска музыкальных нот
f_min = 80
f_max = 1200
df = 1.0

freqs = np.arange(f_min, f_max, df)
spectrum = np.zeros(len(freqs), dtype=complex)
dt = t_short[1] - t_short[0]

print(f"Диапазон: {f_min}-{f_max} Гц, шаг {df} Гц")
print("Интегрирование...")

for i, nu in enumerate(freqs):
    if i % 200 == 0:
        print(f"  {i}/{len(freqs)} ({i / len(freqs) * 100:.0f}%)")

    kernel = np.exp(-1j * 2 * np.pi * nu * t_short)
    spectrum[i] = np.trapezoid(data_short * kernel, dx=dt)

print("  Готово")

magnitude = np.abs(spectrum)
magnitude_norm = magnitude / np.max(magnitude)


# График полного спектра
plt.figure(figsize=(12, 5))
plt.plot(freqs, magnitude_norm, linewidth=1, color='red')
plt.xlabel('Частота, Гц')
plt.ylabel('|f̂(ν)| (нормированный)')
plt.title('Спектр аккорда')
plt.grid(alpha=0.3)
plt.xlim(f_min, f_max)
plt.ylim(0, 1.1)
plt.tight_layout()
plt.savefig('figures/task3_spectrum_full.png', dpi=150, bbox_inches='tight')
plt.show()


# Поиск пиков в спектре
print("\nПоиск основных частот...")

peaks, properties = find_peaks(magnitude_norm,
                               height=0.05,
                               distance=15,
                               prominence=0.02,
                               width=1)

peak_freqs = freqs[peaks]
peak_heights = magnitude_norm[peaks]

# Сортировка по амплитуде
sorted_idx = np.argsort(peak_heights)[::-1]
peak_freqs_sorted = peak_freqs[sorted_idx]
peak_heights_sorted = peak_heights[sorted_idx]

print(f"Найдено {len(peak_freqs_sorted)} значимых пиков")


# Преобразование частоты в музыкальную ноту
def freq_to_note(freq):
    """Преобразует частоту в название ноты (например, A4)"""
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


# Справочник стандартных частот нот
note_freqs = {
    'C4': 261.63, 'C#4': 277.18, 'D4': 293.66, 'D#4': 311.13, 'E4': 329.63,
    'F4': 349.23, 'F#4': 369.99, 'G4': 392.00, 'G#4': 415.30, 'A4': 440.00,
    'A#4': 466.16, 'B4': 493.88, 'C5': 523.25, 'C#5': 554.37, 'D5': 587.33,
    'D#5': 622.25, 'E5': 659.25, 'F5': 698.46, 'F#5': 739.99, 'G5': 783.99,
    'G#5': 830.61, 'A5': 880.00, 'A#5': 932.33, 'B5': 987.77
}

print("\nОсновные частоты и ноты:")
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


# Детальный график спектра с подписями нот
plt.figure(figsize=(14, 8))

# Полный спектр
plt.subplot(2, 1, 1)
plt.plot(freqs, magnitude_norm, linewidth=1, color='red')
plt.xlabel('Частота, Гц')
plt.ylabel('|f̂(ν)|')
plt.title('Полный спектр (80-1200 Гц)')
plt.grid(alpha=0.3)
plt.xlim(80, 1200)
plt.ylim(0, 1.1)
plt.plot(peak_freqs_sorted[:10], peak_heights_sorted[:10], 'o',
         color='blue', markersize=6, label='Пики')
plt.legend()

# Детальный вид диапазона музыкальных нот
plt.subplot(2, 1, 2)
plt.plot(freqs, magnitude_norm, linewidth=1.5, color='red')
plt.xlabel('Частота, Гц')
plt.ylabel('|f̂(ν)|')
plt.title('Детальный спектр с идентифицированными нотами (200-600 Гц)')
plt.grid(alpha=0.3)
plt.xlim(200, 600)
plt.ylim(0, 1.1)

for i in range(min(10, len(peak_freqs_sorted))):
    freq = peak_freqs_sorted[i]
    amp = peak_heights_sorted[i]

    if 200 <= freq <= 600:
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


# Определение аккорда по основным нотам
def identify_chord(notes):
    """Определяет аккорд по набору нот"""
    note_names = [n[:-1] for n in notes[:4] if len(n) > 1]

    chords = {
        'C-dur': {'C', 'E', 'G'},
        'G-dur': {'G', 'B', 'D'},
        'D-dur': {'D', 'F#', 'A'},
        'A-dur': {'A', 'C#', 'E'},
        'E-dur': {'E', 'G#', 'B'},
        'F-dur': {'F', 'A', 'C'},
        'A-minor': {'A', 'C', 'E'},
        'E-minor': {'E', 'G', 'B'},
        'D-minor': {'D', 'F', 'A'},
    }

    for chord_name, chord_notes in chords.items():
        if chord_notes.issubset(set(note_names[:3])):
            return chord_name

    return "не определён"


print("\nАнализ аккорда:")
print(f"Основные ноты: {', '.join(top_notes[:6])}")
print(f"Первые три ноты: {', '.join(top_notes[:3])}")
print(f"Аккорд: {identify_chord(top_notes)}")


# Сохранение результатов в файл
with open('figures/task3_results.txt', 'w', encoding='utf-8') as f:
    f.write("=" * 70 + "\n")
    f.write("ЛАБОРАТОРНАЯ РАБОТА №2 — ЗАДАНИЕ 3\n")
    f.write("=" * 70 + "\n\n")
    f.write(f"Файл: {filename}\n")
    f.write(f"Частота дискретизации: {samplerate} Гц\n")
    f.write(f"Анализируемый участок: первые {duration} с\n")
    f.write(f"Метод: численное интегрирование (метод трапеций)\n")
    f.write(f"Диапазон частот: {f_min}-{f_max} Гц\n\n")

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

print("\nРезультаты сохранены в файл: figures/task3_results.txt")
print("Работа завершена")