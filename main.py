import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
import os

# =============================================================================
# 1. ВЕЩЕСТВЕННОЕ ПРЕОБРАЗОВАНИЕ ФУРЬЕ
# =============================================================================

plt.rcParams['figure.figsize'] = [10, 6]
plt.rcParams['figure.dpi'] = 100

# Унитарное преобразование с угловой частотой (коэффициент 1/sqrt(2π))
def unitary_factor():
    return 1 / np.sqrt(2 * np.pi)

# ------------------------------------------------------------
# 1.1 Прямоугольная функция
def rect(t, a, b):
    return a * (np.abs(t) <= b)

def rect_fourier(omega, a, b):
    # f̂(ω) = a * 2 sin(bω) / ω * 1/√(2π)
    with np.errstate(divide='ignore', invalid='ignore'):
        res = a * 2 * np.sin(b * omega) / omega
        res[np.abs(omega) < 1e-10] = a * 2 * b  # предел при ω→0
    return unitary_factor() * res

# ------------------------------------------------------------
# 1.2 Треугольная функция
def triangle(t, a, b):
    return np.where(np.abs(t) <= b, a - a * np.abs(t) / b, 0)

def triangle_fourier(omega, a, b):
    # f̂(ω) = 2a/(b ω²) (1 - cos(bω)) * 1/√(2π)
    with np.errstate(divide='ignore', invalid='ignore'):
        res = 2 * a / b * (1 - np.cos(b * omega)) / (omega ** 2)
        res[np.abs(omega) < 1e-10] = a * b  # предел при ω→0
    return unitary_factor() * res

# ------------------------------------------------------------
# 1.3 Кардинальный синус (sinc)
def sinc_func(t, a, b):
    # Используем определение sinc(x) = sin(x)/x
    with np.errstate(divide='ignore', invalid='ignore'):
        return a * np.sinc(b * t / np.pi)  # numpy.sinc(x) = sin(πx)/(πx)

def sinc_fourier(omega, a, b):
    # Для sinc(bt) Фурье-образ (унитарный) = a * √(π/2) / b * rect(ω/(2b))
    res = np.zeros_like(omega)
    mask = np.abs(omega) <= b
    res[mask] = a * np.sqrt(np.pi / 2) / b
    return unitary_factor() * res * np.sqrt(2 * np.pi)  # корректировка нормировки

# ------------------------------------------------------------
# 1.4 Функция Гаусса
def gaussian(t, a, b):
    return a * np.exp(-b * t ** 2)

def gaussian_fourier(omega, a, b):
    # f̂(ω) = a/√(2b) * exp(-ω²/(4b))
    return a / np.sqrt(2 * b) * np.exp(-omega ** 2 / (4 * b))

# ------------------------------------------------------------
# 1.5 Двустороннее затухание
def exp_decay(t, a, b):
    return a * np.exp(-b * np.abs(t))

def exp_decay_fourier(omega, a, b):
    # f̂(ω) = √(2/π) * a b / (b² + ω²)
    return np.sqrt(2 / np.pi) * a * b / (b ** 2 + omega ** 2)

# ------------------------------------------------------------
# Наборы параметров (a, b) для каждой функции
params_rect = [(1, 1), (2, 0.5), (0.5, 2)]
params_tri = [(1, 1), (2, 0.5), (0.5, 2)]
params_sinc = [(1, 1), (2, 0.5), (0.5, 2)]
params_gauss = [(1, 1), (2, 0.5), (0.5, 2)]
params_exp = [(1, 1), (2, 0.5), (0.5, 2)]

# Временная и частотная оси
t = np.linspace(-5, 5, 1000)
omega = np.linspace(-10, 10, 1000)

def plot_functions_and_spectra(name, func, func_fourier, params):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    colors = ['b', 'r', 'g']
    for i, (a, b) in enumerate(params):
        y = func(t, a, b)
        Y = func_fourier(omega, a, b)
        ax1.plot(t, y, color=colors[i], label=f'a={a}, b={b}')
        ax2.plot(omega, Y, color=colors[i], label=f'a={a}, b={b}')
    ax1.set_xlabel('t')
    ax1.set_ylabel('f(t)')
    ax1.set_title(f'{name} – оригинал')
    ax1.legend()
    ax1.grid(True)
    ax2.set_xlabel('ω')
    ax2.set_ylabel('f̂(ω)')
    ax2.set_title(f'{name} – Фурье-образ')
    ax2.legend()
    ax2.grid(True)
    plt.tight_layout()
    plt.savefig(f'fig_{name.lower().replace(" ", "_")}.png')
    plt.show()

# Генерация графиков для всех пяти функций
plot_functions_and_spectra('Прямоугольная', rect, rect_fourier, params_rect)
plot_functions_and_spectra('Треугольная', triangle, triangle_fourier, params_tri)
plot_functions_and_spectra('Кардинальный синус', sinc_func, sinc_fourier, params_sinc)
plot_functions_and_spectra('Гаусса', gaussian, gaussian_fourier, params_gauss)
plot_functions_and_spectra('Двустороннее затухание', exp_decay, exp_decay_fourier, params_exp)

# ------------------------------------------------------------
# Проверка равенства Парсеваля (численно)
def parseval_check(func, func_fourier, a, b, t_span=(-10, 10), omega_span=(-20, 20)):
    t = np.linspace(t_span[0], t_span[1], 5000)
    omega = np.linspace(omega_span[0], omega_span[1], 5000)
    dt = t[1] - t[0]
    dω = omega[1] - omega[0]
    f = func(t, a, b)
    F = func_fourier(omega, a, b)
    E_time = np.trapz(np.abs(f) ** 2, dx=dt)
    E_freq = np.trapz(np.abs(F) ** 2, dx=dω)
    return E_time, E_freq, np.abs(E_time - E_freq) / E_time

print("\n=== ПРОВЕРКА РАВЕНСТВА ПАРСЕВАЛЯ ===")
for name, func, func_fourier, params in [
    ("Прямоугольная", rect, rect_fourier, params_rect),
    ("Треугольная", triangle, triangle_fourier, params_tri),
    ("Кардинальный синус", sinc_func, sinc_fourier, params_sinc),
    ("Гаусса", gaussian, gaussian_fourier, params_gauss),
    ("Двустороннее затухание", exp_decay, exp_decay_fourier, params_exp)
]:
    for a, b in params:
        E_t, E_w, rel_err = parseval_check(func, func_fourier, a, b)
        print(f"{name}: a={a}, b={b} -> ∫|f|² dt = {E_t:.6f}, ∫|f̂|² dω = {E_w:.6f}, отн.ошибка = {rel_err:.2e}")

