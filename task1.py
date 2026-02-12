#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
ЛАБОРАТОРНАЯ РАБОТА №2: НЕПРЕРЫВНОЕ ПРЕОБРАЗОВАНИЕ ФУРЬЕ
ЗАДАНИЕ 1: ВЕЩЕСТВЕННОЕ ПРЕОБРАЗОВАНИЕ ФУРЬЕ
ИСПРАВЛЕННАЯ ВЕРСИЯ: кардинальный синус sinc(bt) = sin(bt)/(bt)
"""

import numpy as np
import matplotlib.pyplot as plt
import os

os.makedirs('figures', exist_ok=True)


# ============================================================================
# 1. ПРЯМОУГОЛЬНАЯ ФУНКЦИЯ
# ============================================================================

def rect(t, a, b):
    """Прямоугольная функция: a при |t| ≤ b, иначе 0"""
    return a * (np.abs(t) <= b)


def rect_fourier(omega, a, b):
    """Фурье-образ прямоугольной функции: (1/√(2π)) · 2a·sin(bω)/ω"""
    res = np.zeros_like(omega)
    mask = np.abs(omega) > 1e-10
    res[mask] = 2 * a * np.sin(b * omega[mask]) / omega[mask]
    res[np.abs(omega) <= 1e-10] = 2 * a * b
    return res / np.sqrt(2 * np.pi)


# ============================================================================
# 2. ТРЕУГОЛЬНАЯ ФУНКЦИЯ
# ============================================================================

def triangle(t, a, b):
    """Треугольная функция: a - a|t|/b при |t| ≤ b"""
    return np.where(np.abs(t) <= b, a - a * np.abs(t) / b, 0)


def triangle_fourier(omega, a, b):
    """Фурье-образ треугольной функции: (1/√(2π)) · 2a(1-cos(bω))/(bω²)"""
    res = np.zeros_like(omega)
    mask = np.abs(omega) > 1e-10
    res[mask] = 2 * a / b * (1 - np.cos(b * omega[mask])) / (omega[mask] ** 2)
    res[np.abs(omega) <= 1e-10] = a * b
    return res / np.sqrt(2 * np.pi)


# ============================================================================
# 3. КАРДИНАЛЬНЫЙ СИНУС - ИСПРАВЛЕНО!
#    f(t) = a · sinc(bt) = a · sin(bt)/(bt)
#    f̂(ω) = (1/√(2π)) · (aπ/b) · rect(ω/(2b))
# ============================================================================

def cardinal_sinc(t, a, b):
    """Кардинальный синус: f(t) = a · sinc(bt) = a · sin(bt)/(bt)"""
    with np.errstate(divide='ignore', invalid='ignore'):
        res = a * np.sin(b * t) / (b * t)
        # Предел при t → 0 равен a
        res[np.abs(t) < 1e-10] = a
    return res


def cardinal_sinc_fourier(omega, a, b):
    """
    Фурье-образ кардинального синуса:
    f̂(ω) = (1/√(2π)) · (aπ/b) · rect(ω/(2b))
    где rect(x) = 1 при |x| ≤ 1, иначе 0
    """
    res = np.zeros_like(omega)
    mask = np.abs(omega) <= b
    res[mask] = a * np.pi / b
    return res / np.sqrt(2 * np.pi)


# ============================================================================
# 4. ФУНКЦИЯ ГАУССА
# ============================================================================

def gaussian(t, a, b):
    """Функция Гаусса: f(t) = a·exp(-b·t²)"""
    return a * np.exp(-b * t ** 2)


def gaussian_fourier(omega, a, b):
    """Фурье-образ функции Гаусса: (1/√(2π)) · a√(π/b)·exp(-ω²/(4b))"""
    return a * np.sqrt(np.pi / b) * np.exp(-omega ** 2 / (4 * b)) / np.sqrt(2 * np.pi)


# ============================================================================
# 5. ДВУСТОРОННЕЕ ЗАТУХАНИЕ
# ============================================================================

def exp_decay(t, a, b):
    """Двустороннее затухание: f(t) = a·exp(-b|t|)"""
    return a * np.exp(-b * np.abs(t))


def exp_decay_fourier(omega, a, b):
    """Фурье-образ: (1/√(2π)) · 2ab/(b² + ω²)"""
    return (2 * a * b / (b ** 2 + omega ** 2)) / np.sqrt(2 * np.pi)


# ============================================================================
# ПАРАМЕТРЫ ДЛЯ ИССЛЕДОВАНИЯ
# ============================================================================

params = {
    'rect': [(1, 1), (2, 0.5), (0.5, 2)],
    'triangle': [(1, 1), (2, 0.5), (0.5, 2)],
    'sinc': [(1, 1), (2, 0.5), (0.5, 2)],
    'gaussian': [(1, 1), (2, 0.5), (0.5, 2)],
    'exp_decay': [(1, 1), (2, 0.5), (0.5, 2)]
}

# Диапазоны для графиков
t_plot = np.linspace(-10, 10, 2000)
omega_plot = np.linspace(-10, 10, 2000)

# Диапазоны для интегрирования
t_integral = np.linspace(-200, 200, 100000)
omega_integral = np.linspace(-200, 200, 100000)

colors = ['blue', 'red', 'green']


# ============================================================================
# ПОСТРОЕНИЕ ГРАФИКОВ
# ============================================================================

def plot_function(name, func, func_fourier, params_set, t_lim=None, omega_lim=None):
    """Построение графиков оригинала и Фурье-образа"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    for i, (a, b) in enumerate(params_set):
        # Оригинал
        y = func(t_plot, a, b)
        ax1.plot(t_plot, y, color=colors[i], linewidth=2, label=f'a={a}, b={b}')

        # Фурье-образ
        Y = func_fourier(omega_plot, a, b)
        ax2.plot(omega_plot, Y, color=colors[i], linewidth=2, label=f'a={a}, b={b}')

    ax1.set_xlabel('t', fontsize=12)
    ax1.set_ylabel('f(t)', fontsize=12)
    ax1.set_title(f'{name}\nОригинал', fontsize=14)
    ax1.legend()
    ax1.grid(alpha=0.3)
    ax1.axhline(y=0, color='black', linewidth=0.5)
    ax1.axvline(x=0, color='black', linewidth=0.5)
    if t_lim:
        ax1.set_xlim(t_lim)

    ax2.set_xlabel('ω', fontsize=12)
    ax2.set_ylabel('|f̂(ω)|', fontsize=12)
    ax2.set_title(f'{name}\nФурье-образ', fontsize=14)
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


print("1. Прямоугольная функция...")
plot_function('Прямоугольная', rect, rect_fourier, params['rect'],
              t_lim=(-3, 3), omega_lim=(-10, 10))

print("2. Треугольная функция...")
plot_function('Треугольная', triangle, triangle_fourier, params['triangle'],
              t_lim=(-3, 3), omega_lim=(-10, 10))

print("3. Кардинальный синус (sinc) - ИСПРАВЛЕНО!")
plot_function('Кардинальный синус sinc(bt)', cardinal_sinc, cardinal_sinc_fourier, params['sinc'],
              t_lim=(-10, 10), omega_lim=(-10, 10))

print("4. Функция Гаусса...")
plot_function('Гаусса', gaussian, gaussian_fourier, params['gaussian'],
              t_lim=(-3, 3), omega_lim=(-6, 6))

print("5. Двустороннее затухание...")
plot_function('Двустороннее затухание', exp_decay, exp_decay_fourier, params['exp_decay'],
              t_lim=(-3, 3), omega_lim=(-10, 10))

# ============================================================================
# ПРОВЕРКА РАВЕНСТВА ПАРСЕВАЛЯ
# ============================================================================

print("\n" + "=" * 70)
print("ПРОВЕРКА РАВЕНСТВА ПАРСЕВАЛЯ")
print("=" * 70)

functions = [
    ("Прямоугольная", rect, rect_fourier, params['rect']),
    ("Треугольная", triangle, triangle_fourier, params['triangle']),
    ("Кардинальный синус (sinc)", cardinal_sinc, cardinal_sinc_fourier, params['sinc']),
    ("Гаусса", gaussian, gaussian_fourier, params['gaussian']),
    ("Двустороннее затухание", exp_decay, exp_decay_fourier, params['exp_decay'])
]

for name, func, func_fourier, params_set in functions:
    print(f"\n{name}:")
    print("-" * 50)
    for a, b in params_set:
        f = func(t_integral, a, b)
        F = func_fourier(omega_integral, a, b)

        E_time = np.trapezoid(f * f, dx=t_integral[1] - t_integral[0])
        E_freq = np.trapezoid(F * F, dx=omega_integral[1] - omega_integral[0])

        rel_error = abs(E_time - E_freq) / E_time
        print(
            f"a={a:4.1f}, b={b:4.1f}:  ∫|f|² dt = {E_time:10.6f},  ∫|f̂|² dω = {E_freq:10.6f},  отн.ошибка = {rel_error:8.2e}")

# ============================================================================
# ДОПОЛНИТЕЛЬНО: ДЕМОНСТРАЦИЯ ДУАЛЬНОСТИ sinc ↔ rect
# ============================================================================

print("\n" + "=" * 70)
print("ДЕМОНСТРАЦИЯ ДУАЛЬНОСТИ sinc ↔ rect")
print("=" * 70)

plt.figure(figsize=(14, 10))

# Случай 1: sinc в времени, rect в частоте
plt.subplot(2, 2, 1)
t_sinc = np.linspace(-10, 10, 1000)
plt.plot(t_sinc, cardinal_sinc(t_sinc, 1, 1), 'b-', linewidth=2)
plt.xlabel('t')
plt.ylabel('f(t)')
plt.title('Кардинальный синус: f(t) = sinc(t)')
plt.grid(alpha=0.3)
plt.xlim(-10, 10)

plt.subplot(2, 2, 2)
omega_rect = np.linspace(-5, 5, 1000)
plt.plot(omega_rect, cardinal_sinc_fourier(omega_rect, 1, 1), 'r-', linewidth=2)
plt.xlabel('ω')
plt.ylabel('|f̂(ω)|')
plt.title('Фурье-образ: прямоугольный спектр (ширина 2)')
plt.grid(alpha=0.3)
plt.xlim(-5, 5)
plt.ylim(0, 1.2)

# Случай 2: rect в времени, sinc в частоте
plt.subplot(2, 2, 3)
t_rect = np.linspace(-3, 3, 1000)
plt.plot(t_rect, rect(t_rect, 1, 1), 'b-', linewidth=2)
plt.xlabel('t')
plt.ylabel('f(t)')
plt.title('Прямоугольная функция: f(t) = rect(t)')
plt.grid(alpha=0.3)
plt.xlim(-3, 3)

plt.subplot(2, 2, 4)
omega_sinc = np.linspace(-10, 10, 1000)
plt.plot(omega_sinc, rect_fourier(omega_sinc, 1, 1), 'r-', linewidth=2)
plt.xlabel('ω')
plt.ylabel('|f̂(ω)|')
plt.title('Фурье-образ: кардинальный синус (sinc-спектр)')
plt.grid(alpha=0.3)
plt.xlim(-10, 10)

plt.tight_layout()
plt.savefig('figures/duality_sinc_rect.png', dpi=150, bbox_inches='tight')
plt.show()

print("\n" + "=" * 70)
print("ВЫВОД ПО ИСПРАВЛЕННОМУ РАЗДЕЛУ 1:")
print("=" * 70)
print("""
1. Кардинальный синус sinc(bt) = sin(bt)/(bt) - функция с КОНЕЧНОЙ энергией
2. Его Фурье-образ - ПРЯМОУГОЛЬНЫЙ спектр шириной 2b
3. Демонстрируется ПОЛНАЯ ДУАЛЬНОСТЬ с прямоугольной функцией:
   - Прямоугольник во времени ↔ sinc в частоте
   - sinc во времени ↔ прямоугольник в частоте
4. Равенство Парсеваля ВЫПОЛНЯЕТСЯ с высокой точностью
5. Ошибка в предыдущей версии (исследование sin(bt)) ИСПРАВЛЕНА
""")