"""
ЗАДАНИЕ 2: КОМПЛЕКСНОЕ (СДВИГ ФУНКЦИИ)
"""

import numpy as np
import matplotlib.pyplot as plt
import os

os.makedirs('figures', exist_ok=True)


# ВЫБОР ФУНКЦИИ ИЗ ЗАДАНИЯ 1 - Гаусс
def gaussian(t, a, b):
    """f(t) = a·exp(-b·t²)"""
    return a * np.exp(-b * t ** 2)

def gaussian_fourier(omega, a, b):
    """f̂(ω) = (1/√(2π))·a·√(π/b)·exp(-ω²/(4b))"""
    return a * np.sqrt(np.pi / b) * np.exp(-omega ** 2 / (4 * b)) / np.sqrt(2 * np.pi)


# ПАРАМЕТРЫ

a0, b0 = 1.0, 1.0                          # фиксированный набор параметров
c_vals = [-2.0, 1.0, 3.0]                  # три значения сдвига
t = np.linspace(-6, 6, 2000)              # временная ось
omega = np.linspace(-8, 8, 2000)          # частотная ось
colors = ['blue', 'red', 'green']         # цвета для графиков



# 1. СДВИНУТАЯ ФУНКЦИЯ И ЕЁ ФУРЬЕ-ОБРАЗ
def shifted_gaussian(t, c, a, b):
    """g(t) = f(t + c) = a·exp(-b·(t + c)²)"""
    return a * np.exp(-b * (t + c) ** 2)

def shifted_gaussian_fourier(omega, c, a, b):
    """ĝ(ω) = e^(iωc)·f̂(ω)"""
    return gaussian_fourier(omega, a, b) * np.exp(1j * omega * c)



# 2. ГРАФИК ОРИГИНАЛА g(t) ДЛЯ ТРЁХ СДВИГОВ
plt.figure(figsize=(12, 4))
for i, c in enumerate(c_vals):
    g = shifted_gaussian(t, c, a0, b0)
    plt.plot(t, g, color=colors[i], linewidth=2, label=f'c = {c}')

plt.xlabel('t')
plt.ylabel('g(t)')
plt.title('Сдвинутая функция Гаусса: g(t) = f(t + c), f(t) = exp(-t²)')
plt.legend()
plt.grid(alpha=0.3)
plt.axhline(y=0, color='black', linewidth=0.5)
plt.axvline(x=0, color='black', linewidth=0.5)
plt.xlim(-6, 6)
plt.tight_layout()
plt.savefig('figures/task2_original.png', dpi=150, bbox_inches='tight')
plt.show()


# 3. ГРАФИКИ Re(ĝ), Im(ĝ) и |ĝ| ДЛЯ ТРЁХ СДВИГОВ
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 5))

for i, c in enumerate(c_vals):
    G = shifted_gaussian_fourier(omega, c, a0, b0)
    ax1.plot(omega, np.real(G), color=colors[i], linewidth=2, label=f'c = {c}')
    ax2.plot(omega, np.imag(G), color=colors[i], linewidth=2, label=f'c = {c}')
    ax3.plot(omega, np.abs(G), color=colors[i], linewidth=2, label=f'c = {c}')

# Вещественная часть
ax1.set_xlabel('ω')
ax1.set_ylabel('Re(ĝ(ω))')
ax1.set_title('Вещественная часть')
ax1.legend()
ax1.grid(alpha=0.3)
ax1.axhline(y=0, color='black', linewidth=0.5)
ax1.axvline(x=0, color='black', linewidth=0.5)
ax1.set_xlim(-8, 8)

# Мнимая часть
ax2.set_xlabel('ω')
ax2.set_ylabel('Im(ĝ(ω))')
ax2.set_title('Мнимая часть')
ax2.legend()
ax2.grid(alpha=0.3)
ax2.axhline(y=0, color='black', linewidth=0.5)
ax2.axvline(x=0, color='black', linewidth=0.5)
ax2.set_xlim(-8, 8)

# Модуль
ax3.set_xlabel('ω')
ax3.set_ylabel('|ĝ(ω)|')
ax3.set_title('Модуль')
ax3.legend()
ax3.grid(alpha=0.3)
ax3.axhline(y=0, color='black', linewidth=0.5)
ax3.axvline(x=0, color='black', linewidth=0.5)
ax3.set_xlim(-8, 8)

plt.tight_layout()
plt.savefig('figures/task2_spectrum.png', dpi=150, bbox_inches='tight')
plt.show()


# 4. ДОПОЛНИТЕЛЬНО: МОДУЛЬ НЕ ЗАВИСИТ ОТ СДВИГА
plt.figure(figsize=(10, 6))
F0 = gaussian_fourier(omega, a0, b0)
plt.plot(omega, np.abs(F0), 'black', linewidth=3, linestyle='--', label='|f̂(ω)| (без сдвига)')

for i, c in enumerate(c_vals):
    G = shifted_gaussian_fourier(omega, c, a0, b0)
    plt.plot(omega, np.abs(G), color=colors[i], linewidth=1.5, alpha=0.7, label=f'|ĝ(ω)|, c = {c}')

plt.xlabel('ω')
plt.ylabel('|Ĝ(ω)|')
plt.title('Модуль Фурье-образа НЕ ЗАВИСИТ от параметра сдвига c')
plt.legend()
plt.grid(alpha=0.3)
plt.axhline(y=0, color='black', linewidth=0.5)
plt.axvline(x=0, color='black', linewidth=0.5)
plt.xlim(-8, 8)
plt.tight_layout()
plt.savefig('figures/task2_modulus.png', dpi=150, bbox_inches='tight')
plt.show()


# 5. ЧИСЛЕННАЯ ПРОВЕРКА ТЕОРЕМЫ О СДВИГЕ
print("ЗАДАНИЕ 2: ПРОВЕРКА ТЕОРЕМЫ О СДВИГЕ")
print(f"\nФункция: Гаусса f(t), a = {a0}, b = {b0}")
print(f"Сдвиги: c = {c_vals}")
print("\nПроверка: ")

test_w = [0, 1, 2, 3, 4, 5]
print(f"{'ω':>4} | {'c':>4} | {'max|ĝ - e^(iωc)f̂|':>25} | {'Совпадает'}")
print("-"*60)

for c in c_vals:
    for w in test_w:
        G_num = shifted_gaussian_fourier(w, c, a0, b0)
        G_theory = gaussian_fourier(w, a0, b0) * np.exp(1j * w * c)
        diff = np.max(np.abs(G_num - G_theory))
        print(f"{w:4.1f} | {c:4.1f} | {diff:25.15e} | {'ДА' if diff < 1e-12 else 'НЕТ'}")