"""
Задание 1: вещественное преобразование Фурье
"""

import numpy as np
import matplotlib.pyplot as plt
import os

os.makedirs('figures', exist_ok=True)


# Прямоугольная функция
def rect(t, a, b):
    """f(t) = a при |t| <= b, иначе 0"""
    return a * (np.abs(t) <= b)


def rect_fourier(omega, a, b):
    """Фурье-образ прямоугольной функции"""
    res = np.zeros_like(omega)
    # Обработка особой точки omega = 0 через предел
    mask = np.abs(omega) > 1e-10
    res[mask] = 2 * a * np.sin(b * omega[mask]) / omega[mask]
    res[~mask] = 2 * a * b
    return res / np.sqrt(2 * np.pi)


# Треугольная функция
def triangle(t, a, b):
    """f(t) = a - a|t|/b при |t| <= b, иначе 0"""
    return np.where(np.abs(t) <= b, a - a * np.abs(t) / b, 0)


def triangle_fourier(omega, a, b):
    """Фурье-образ треугольной функции"""
    res = np.zeros_like(omega)
    mask = np.abs(omega) > 1e-10
    res[mask] = 2 * a / b * (1 - np.cos(b * omega[mask])) / (omega[mask] ** 2)
    res[~mask] = a * b
    return res / np.sqrt(2 * np.pi)


# Кардинальный синус
def cardinal_sinc(t, a, b):
    """f(t) = a * sin(bt) / (bt), предел при t->0 равен a"""
    with np.errstate(divide='ignore', invalid='ignore'):
        res = a * np.sin(b * t) / (b * t)
        res[np.abs(t) < 1e-10] = a
    return res


def cardinal_sinc_fourier(omega, a, b):
    """
    Фурье-образ кардинального синуса — прямоугольный спектр
    Ширина спектра: 2b, высота: a*pi/(b*sqrt(2*pi))
    """
    res = np.zeros_like(omega)
    mask = np.abs(omega) <= b
    res[mask] = a * np.pi / b
    return res / np.sqrt(2 * np.pi)


# Гауссова функция
def gaussian(t, a, b):
    """f(t) = a * exp(-b * t^2)"""
    return a * np.exp(-b * t ** 2)


def gaussian_fourier(omega, a, b):
    """Фурье-образ гауссианы — тоже гауссиана"""
    return a * np.sqrt(np.pi / b) * np.exp(-omega ** 2 / (4 * b)) / np.sqrt(2 * np.pi)


# Двустороннее экспоненциальное затухание
def exp_decay(t, a, b):
    """f(t) = a * exp(-b * |t|)"""
    return a * np.exp(-b * np.abs(t))


def exp_decay_fourier(omega, a, b):
    """Фурье-образ — лоренциан"""
    return (2 * a * b / (b ** 2 + omega ** 2)) / np.sqrt(2 * np.pi)


# Параметры для построения графиков
params = {
    'rect': [(1, 1), (2, 0.5), (0.5, 2)],
    'triangle': [(1, 1), (2, 0.5), (0.5, 2)],
    'sinc': [(1, 1), (2, 0.5), (0.5, 2)],
    'gaussian': [(1, 1), (2, 0.5), (0.5, 2)],
    'exp_decay': [(1, 1), (2, 0.5), (0.5, 2)]
}

t_plot = np.linspace(-10, 10, 2000)
omega_plot = np.linspace(-10, 10, 2000)

# Расширенные диапазоны для проверки Парсеваля
t_integral = np.linspace(-200, 200, 100000)
omega_integral = np.linspace(-200, 200, 100000)

colors = ['blue', 'red', 'green']


# Функция построения графиков оригинала и спектра
def plot_function(name, func, func_fourier, params_set, t_lim=None, omega_lim=None):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    for i, (a, b) in enumerate(params_set):
        y = func(t_plot, a, b)
        ax1.plot(t_plot, y, color=colors[i], linewidth=2, label=f'a={a}, b={b}')

        Y = func_fourier(omega_plot, a, b)
        ax2.plot(omega_plot, Y, color=colors[i], linewidth=2, label=f'a={a}, b={b}')

    ax1.set_xlabel('t')
    ax1.set_ylabel('f(t)')
    ax1.set_title(f'{name} — оригинал')
    ax1.legend()
    ax1.grid(alpha=0.3)
    ax1.axhline(y=0, color='black', linewidth=0.5)
    ax1.axvline(x=0, color='black', linewidth=0.5)
    if t_lim:
        ax1.set_xlim(t_lim)

    ax2.set_xlabel('ω')
    ax2.set_ylabel('|f̂(ω)|')
    ax2.set_title(f'{name} — спектр')
    ax2.legend()
    ax2.grid(alpha=0.3)
    ax2.axhline(y=0, color='black', linewidth=0.5)
    ax2.axvline(x=0, color='black', linewidth=0.5)
    if omega_lim:
        ax2.set_xlim(omega_lim)

    plt.tight_layout()
    filename = name.lower().replace(' ', '_').replace('(', '').replace(')', '')
    plt.savefig(f'figures/{filename}.png', dpi=150, bbox_inches='tight')
    plt.show()


# Построение графиков для всех функций
print("1. Прямоугольная функция")
plot_function('Прямоугольная', rect, rect_fourier, params['rect'],
              t_lim=(-3, 3), omega_lim=(-10, 10))

print("2. Треугольная функция")
plot_function('Треугольная', triangle, triangle_fourier, params['triangle'],
              t_lim=(-3, 3), omega_lim=(-10, 10))

print("3. Кардинальный синус")
plot_function('Кардинальный синус sinc(bt)', cardinal_sinc, cardinal_sinc_fourier, params['sinc'],
              t_lim=(-10, 10), omega_lim=(-10, 10))

print("4. Гауссова функция")
plot_function('Гаусса', gaussian, gaussian_fourier, params['gaussian'],
              t_lim=(-3, 3), omega_lim=(-6, 6))

print("5. Двустороннее затухание")
plot_function('Двустороннее затухание', exp_decay, exp_decay_fourier, params['exp_decay'],
              t_lim=(-3, 3), omega_lim=(-10, 10))


# Проверка равенства Парсеваля
print("\nПроверка равенства Парсеваля:")
print("-" * 70)

functions = [
    ("Прямоугольная", rect, rect_fourier, params['rect']),
    ("Треугольная", triangle, triangle_fourier, params['triangle']),
    ("Кардинальный синус", cardinal_sinc, cardinal_sinc_fourier, params['sinc']),
    ("Гаусс", gaussian, gaussian_fourier, params['gaussian']),
    ("Двустороннее затухание", exp_decay, exp_decay_fourier, params['exp_decay'])
]

for name, func, func_fourier, params_set in functions:
    print(f"\n{name}:")
    for a, b in params_set:
        f = func(t_integral, a, b)
        F = func_fourier(omega_integral, a, b)

        E_time = np.trapezoid(f * f, dx=t_integral[1] - t_integral[0])
        E_freq = np.trapezoid(F * F, dx=omega_integral[1] - omega_integral[0])
        rel_error = abs(E_time - E_freq) / E_time

        print(f"  a={a:.1f}, b={b:.1f} | ∫|f|²dt = {E_time:9.6f} | ∫|f̂|²dω = {E_freq:9.6f} | ошибка = {rel_error:.2e}")


# Демонстрация дуальности sinc ↔ rect
print("\nДемонстрация дуальности преобразования Фурье:")

plt.figure(figsize=(14, 10))

# sinc во времени → прямоугольник в частоте
plt.subplot(2, 2, 1)
t_sinc = np.linspace(-10, 10, 1000)
plt.plot(t_sinc, cardinal_sinc(t_sinc, 1, 1), 'b-', linewidth=2)
plt.xlabel('t')
plt.ylabel('f(t)')
plt.title('Кардинальный синус во времени')
plt.grid(alpha=0.3)
plt.xlim(-10, 10)

plt.subplot(2, 2, 2)
omega_rect = np.linspace(-5, 5, 1000)
plt.plot(omega_rect, cardinal_sinc_fourier(omega_rect, 1, 1), 'r-', linewidth=2)
plt.xlabel('ω')
plt.ylabel('|f̂(ω)|')
plt.title('Прямоугольный спектр')
plt.grid(alpha=0.3)
plt.xlim(-5, 5)

# прямоугольник во времени → sinc в частоте
plt.subplot(2, 2, 3)
t_rect = np.linspace(-3, 3, 1000)
plt.plot(t_rect, rect(t_rect, 1, 1), 'b-', linewidth=2)
plt.xlabel('t')
plt.ylabel('f(t)')
plt.title('Прямоугольная функция во времени')
plt.grid(alpha=0.3)
plt.xlim(-3, 3)

plt.subplot(2, 2, 4)
omega_sinc = np.linspace(-10, 10, 1000)
plt.plot(omega_sinc, rect_fourier(omega_sinc, 1, 1), 'r-', linewidth=2)
plt.xlabel('ω')
plt.ylabel('|f̂(ω)|')
plt.title('sinc-спектр')
plt.grid(alpha=0.3)
plt.xlim(-10, 10)

plt.tight_layout()
plt.savefig('figures/duality_sinc_rect.png', dpi=150, bbox_inches='tight')
plt.show()

print("\nДуальность подтверждена: прямоугольник ↔ sinc")