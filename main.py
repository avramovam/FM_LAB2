
"""
ЗАДАНИЕ 1: ВЕЩЕСТВЕННОЕ ПРЕОБРАЗОВАНИЕ ФУРЬЕ
"""

import numpy as np
import matplotlib.pyplot as plt
import os

# Создаем папку для сохранения графиков
os.makedirs('figures', exist_ok=True)

def rect(t, a, b):
    """Прямоугольная функция: a при |t| ≤ b, иначе 0"""
    return a * (np.abs(t) <= b)


def rect_fourier(omega, a, b):
    """Фурье-образ прямоугольной функции"""
    res = np.zeros_like(omega)
    mask = np.abs(omega) > 1e-10  # избегаем деления на ноль
    res[mask] = 2 * a * np.sin(b * omega[mask]) / omega[mask]
    res[np.abs(omega) <= 1e-10] = 2 * a * b  # предел при ω → 0
    return res / np.sqrt(2 * np.pi)


def triangle(t, a, b):
    """Треугольная функция: линейный спад от a до 0 на интервале [-b, b]"""
    return np.where(np.abs(t) <= b, a - a * np.abs(t) / b, 0)


def triangle_fourier(omega, a, b):
    """Фурье-образ треугольной функции"""
    res = np.zeros_like(omega)
    mask = np.abs(omega) > 1e-10
    res[mask] = 2 * a / b * (1 - np.cos(b * omega[mask])) / (omega[mask] ** 2)
    res[np.abs(omega) <= 1e-10] = a * b  # предел при ω → 0
    return res / np.sqrt(2 * np.pi)


def cardinal_sin(t, a, b):
    """Кардинальный синус: f(t) = a * sin(b * t)"""
    return a * np.sin(b * t)


def cardinal_sin_spectrum_plot(omega, a, b):
    """
    Аппроксимация спектра для визуализации.
    Дельта-функции заменяются узкими треугольными импульсами.
    """
    res = np.zeros_like(omega)
    width = 0.1  # ширина импульса

    # пик на положительной частоте ω = b
    mask_pos = np.abs(omega - b) < width
    res[mask_pos] = a * np.sqrt(np.pi / 2) * (1 - np.abs(omega[mask_pos] - b) / width)

    # пик на отрицательной частоте ω = -b
    mask_neg = np.abs(omega + b) < width
    res[mask_neg] = a * np.sqrt(np.pi / 2) * (1 - np.abs(omega[mask_neg] + b) / width)

    return res


def gaussian(t, a, b):
    """Функция Гаусса: колоколообразная кривая"""
    return a * np.exp(-b * t ** 2)


def gaussian_fourier(omega, a, b):
    """Фурье-образ функции Гаусса (тоже гауссиана)"""
    return a * np.sqrt(np.pi / b) * np.exp(-omega ** 2 / (4 * b)) / np.sqrt(2 * np.pi)


def exp_decay(t, a, b):
    """Двустороннее экспоненциальное затухание"""
    return a * np.exp(-b * np.abs(t))


def exp_decay_fourier(omega, a, b):
    """Фурье-образ экспоненты (лоренциан)"""
    return (2 * a * b / (b ** 2 + omega ** 2)) / np.sqrt(2 * np.pi)


params = {
    'rect': [(1, 1), (2, 0.5), (0.5, 2)],
    'triangle': [(1, 1), (2, 0.5), (0.5, 2)],
    'sin': [(1, 1), (2, 0.5), (0.5, 2)],
    'gaussian': [(1, 1), (2, 0.5), (0.5, 2)],
    'exp_decay': [(1, 1), (2, 0.5), (0.5, 2)]
}

# Диапазоны для графиков
t_plot = np.linspace(-5, 5, 2000)  # временная ось
omega_plot = np.linspace(-15, 15, 2000)  # частотная ось

# Диапазоны для интегрирования (широкие, чтобы захватить хвосты)
t_integral = np.linspace(-1000, 1000, 500000)
omega_integral = np.linspace(-2000, 2000, 500000)

# Цвета для трех наборов параметров
colors = ['blue', 'red', 'green']


def plot_function(name, func, func_fourier, params_set, is_sin=False):
    """
    Строит два графика рядом:
    слева - оригинал f(t), справа - модуль Фурье-образа |f̂(ω)|
    """
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(14, 5))

    for i, (a, b) in enumerate(params_set):
        # Оригинал функции
        y = func(t_plot, a, b)
        ax_left.plot(t_plot, y, color=colors[i], linewidth=2,
                     label=f'a={a}, b={b}')

        # Фурье-образ
        if is_sin:
            # Для синуса используем аппроксимацию дельта-функций
            Y = cardinal_sin_spectrum_plot(omega_plot, a, b)
        else:
            Y = func_fourier(omega_plot, a, b)
            if np.iscomplexobj(Y):
                Y = np.abs(Y)

        ax_right.plot(omega_plot, Y, color=colors[i], linewidth=2,
                      label=f'a={a}, b={b}')

    # Настройка левого графика (оригинал)
    ax_left.set_xlabel('t', fontsize=12)
    ax_left.set_ylabel('f(t)', fontsize=12)
    ax_left.set_title(f'{name}\nОригинал', fontsize=14)
    ax_left.legend()
    ax_left.grid(True, alpha=0.3)
    ax_left.axhline(y=0, color='black', linewidth=0.5)
    ax_left.axvline(x=0, color='black', linewidth=0.5)

    # Настройка правого графика (спектр)
    ax_right.set_xlabel('ω', fontsize=12)
    ax_right.set_ylabel('|f̂(ω)|', fontsize=12)
    ax_right.set_title(f'{name}\nФурье-образ', fontsize=14)
    ax_right.legend()
    ax_right.grid(True, alpha=0.3)
    ax_right.axhline(y=0, color='black', linewidth=0.5)
    ax_right.axvline(x=0, color='black', linewidth=0.5)

    plt.tight_layout()

    # Сохраняем в папку figures
    filename = name.lower().replace(' ', '_').replace('(', '').replace(')', '')
    plt.savefig(f'figures/{filename}.png', dpi=150, bbox_inches='tight')
    plt.show()


# Строим графики для всех пяти функций
print("1. Прямоугольная функция...")
plot_function('Прямоугольная', rect, rect_fourier, params['rect'])

print("2. Треугольная функция...")
plot_function('Треугольная', triangle, triangle_fourier, params['triangle'])

print("3. Кардинальный синус (f(t)=a·sin(bt))...")
plot_function('Кардинальный синус', cardinal_sin, None, params['sin'], is_sin=True)

print("4. Функция Гаусса...")
plot_function('Гаусса', gaussian, gaussian_fourier, params['gaussian'])

print("5. Двустороннее затухание...")
plot_function('Двустороннее затухание', exp_decay, exp_decay_fourier, params['exp_decay'])


print("\n" + "=" * 60)
print("ПРОВЕРКА РАВЕНСТВА ПАРСЕВАЛЯ")
print("=" * 60)

# Проверяем только функции с конечной энергией (синус исключаем)
functions_to_check = [
    ("Прямоугольная", rect, rect_fourier, params['rect']),
    ("Треугольная", triangle, triangle_fourier, params['triangle']),
    ("Гаусса", gaussian, gaussian_fourier, params['gaussian']),
    ("Двустороннее затухание", exp_decay, exp_decay_fourier, params['exp_decay'])
]

for name, func, func_fourier, params_set in functions_to_check:
    print(f"\n{name}:")
    print("-" * 40)

    for a, b in params_set:
        # Вычисляем энергию во временной области
        f = func(t_integral, a, b)
        E_time = np.trapezoid(f * f, dx=t_integral[1] - t_integral[0])

        # Вычисляем энергию в частотной области
        F = func_fourier(omega_integral, a, b)
        E_freq = np.trapezoid(F * F, dx=omega_integral[1] - omega_integral[0])

        rel_error = abs(E_time - E_freq) / E_time
        print(
            f"a={a:4.1f}, b={b:4.1f}:  ∫|f|² dt = {E_time:10.6f},  ∫|f̂|² dω = {E_freq:10.6f},  отн.ошибка = {rel_error:8.2e}")
