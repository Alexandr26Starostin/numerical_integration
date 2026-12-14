import os
import numpy as np
import matplotlib.pyplot as plt
from fpdf import FPDF

plt.rcParams['axes.grid'] = True
plt.rcParams['font.size'] = 10

os.makedirs("answer", exist_ok=True)
os.makedirs("img", exist_ok=True)


def show_with_shortcuts(fig):
    """Позволяет закрывать окно графика по нажатию 'q' или 'Escape'."""
    def on_key(event):
        if event.key in ('q', 'escape'):
            plt.close(event.canvas.figure)

    fig.canvas.mpl_connect('key_press_event', on_key)
    plt.show()


# =====================================================================
# ИСХОДНЫЕ ДАННЫЕ ЗАДАЧИ VII.9.5 (в)
# =====================================================================
# Таблица на отрезке [0, 1.2] с шагом h = 0.15 (9 узлов, 8 элементарных отрезков):
x_tab = np.array([0.0, 0.15, 0.30, 0.45, 0.60, 0.75, 0.90, 1.05, 1.20], dtype=float)
f_tab = np.array([1.000000, 1.007568, 1.031121, 1.073456, 1.140228, 1.242129, 1.400176, 1.660300, 2.143460], dtype=float)
a_lim, b_lim = 0.0, 1.2


# =====================================================================
# ИНТЕРПОЛЯЦИЯ ТАБЛИЧНЫХ ДАННЫХ (ЕСТЕСТВЕННЫЙ КУБИЧЕСКИЙ СПЛАЙН)
# =====================================================================

def build_natural_cubic_spline(x, y):
    """Собственная реализация естественного кубического сплайна через трёхдиагональную прогонку."""
    n = len(x) - 1
    h = np.diff(x)
    a = np.zeros(n + 1)
    b = np.zeros(n + 1)
    c = np.zeros(n + 1)
    d = np.zeros(n + 1)

    for i in range(1, n):
        a[i] = h[i - 1] / 6.0
        b[i] = (h[i - 1] + h[i]) / 3.0
        c[i] = h[i] / 6.0
        d[i] = (y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1]

    b[0] = 1.0
    b[n] = 1.0

    # Прямой и обратный ход прогонки
    alpha = np.zeros(n + 1)
    beta = np.zeros(n + 1)
    alpha[0] = -c[0] / b[0]
    beta[0] = d[0] / b[0]
    for i in range(1, n + 1):
        denom = b[i] + a[i] * alpha[i - 1]
        if i < n:
            alpha[i] = -c[i] / denom
        beta[i] = (d[i] - a[i] * beta[i - 1]) / denom

    M = np.zeros(n + 1)
    M[n] = beta[n]
    for i in range(n - 1, -1, -1):
        M[i] = alpha[i] * M[i + 1] + beta[i]
    return M


def eval_spline(x_nodes, y_nodes, M, x_eval):
    """Вычисляет значение кубического сплайна в произвольной точке/массиве точек."""
    x_arr = np.atleast_1d(x_eval).astype(float)
    res = np.zeros_like(x_arr)
    n = len(x_nodes) - 1
    for idx, x in enumerate(x_arr):
        i = int(np.searchsorted(x_nodes, x) - 1)
        i = max(0, min(i, n - 1))
        hi = x_nodes[i + 1] - x_nodes[i]
        dx1 = x_nodes[i + 1] - x
        dx2 = x - x_nodes[i]
        res[idx] = (
            M[i] * (dx1**3) / (6.0 * hi)
            + M[i + 1] * (dx2**3) / (6.0 * hi)
            + (y_nodes[i] - M[i] * hi**2 / 6.0) * (dx1 / hi)
            + (y_nodes[i + 1] - M[i + 1] * hi**2 / 6.0) * (dx2 / hi)
        )
    return float(res[0]) if np.isscalar(x_eval) else res


M_spline = build_natural_cubic_spline(x_tab, f_tab)


def f_continuous(x):
    """Непрерывное восполнение табличной функции (кубический сплайн) для Гаусса, Монте-Карло и средних прямоугольников."""
    return eval_spline(x_tab, f_tab, M_spline, x)


# =====================================================================
# 1. МЕТОДЫ НЬЮТОНА-КОТЕСА
# =====================================================================

def rect_left_tab(x, y):
    """Составная формула левых прямоугольников по таблице с постоянным шагом."""
    h = x[1] - x[0]
    return h * np.sum(y[:-1])


def rect_right_tab(x, y):
    """Составная формула правых прямоугольников по таблице с постоянным шагом."""
    h = x[1] - x[0]
    return h * np.sum(y[1:])


def rect_mid_tab(x, f_func):
    """Составная формула средних прямоугольников (значения в полуцелых узлах через сплайн)."""
    h = x[1] - x[0]
    mids = 0.5 * (x[:-1] + x[1:])
    return h * np.sum(f_func(mids))


def trapezoidal_tab(x, y):
    """Составная формула трапеций по таблице с постоянным шагом."""
    h = x[1] - x[0]
    return h * (0.5 * y[0] + np.sum(y[1:-1]) + 0.5 * y[-1])


def simpson_tab(x, y):
    """Составная формула Симпсона по таблице с чётным числом интервалов."""
    n = len(x) - 1
    if n % 2 != 0:
        raise ValueError("Для формулы Симпсона требуется чётное число отрезков!")
    h = x[1] - x[0]
    return (h / 3.0) * (y[0] + y[-1] + 4.0 * np.sum(y[1:-1:2]) + 2.0 * np.sum(y[2:-2:2]))


def runge_estimate(I_h, I_2h, p):
    """
    Оценка погрешности по правилу Рунге при удвоении шага (h -> 2h):
    R_h ≈ |I_h - I_{2h}| / (2^p - 1),
    уточнённое по Ричардсону значение: I_R = I_h + (I_h - I_{2h}) / (2^p - 1).
    """
    err = abs(I_h - I_2h) / (2**p - 1.0)
    refined = I_h + (I_h - I_2h) / (2**p - 1.0)
    return err, refined


# =====================================================================
# 2. КВАДРАТУРНЫЕ ФОРМУЛЫ ГАУССА (ТАБЛИЦА НА [-1, 1] С ПЕРЕНОСОМ НА [a, b])
# =====================================================================

GAUSS_TABLE = {
    2: {
        "nodes": np.array([-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)]),
        "weights": np.array([1.0, 1.0])
    },
    3: {
        "nodes": np.array([-np.sqrt(0.6), 0.0, np.sqrt(0.6)]),
        "weights": np.array([5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0])
    },
    4: {
        "nodes": np.array([
            -np.sqrt((3.0 + 2.0 * np.sqrt(1.2)) / 7.0),
            -np.sqrt((3.0 - 2.0 * np.sqrt(1.2)) / 7.0),
            np.sqrt((3.0 - 2.0 * np.sqrt(1.2)) / 7.0),
            np.sqrt((3.0 + 2.0 * np.sqrt(1.2)) / 7.0),
        ]),
        "weights": np.array([
            (18.0 - np.sqrt(30.0)) / 36.0,
            (18.0 + np.sqrt(30.0)) / 36.0,
            (18.0 + np.sqrt(30.0)) / 36.0,
            (18.0 - np.sqrt(30.0)) / 36.0,
        ])
    }
}


def gauss_quadrature(f_func, a, b, n_points):
    """
    Вычисляет интеграл на [a, b] по квадратуре Гаусса с n_points узлами
    через линейную замену x = (a + b)/2 + ((b - a)/2) * t.
    """
    t_nodes = GAUSS_TABLE[n_points]["nodes"]
    c_weights = GAUSS_TABLE[n_points]["weights"]
    mid = 0.5 * (a + b)
    half_len = 0.5 * (b - a)
    x_mapped = mid + half_len * t_nodes
    return half_len * np.sum(c_weights * f_func(x_mapped)), x_mapped


# =====================================================================
# 3. МЕТОД МОНТЕ-КАРЛО ДЛЯ РАСЧЁТА ОПРЕДЕЛЁННОГО ИНТЕГРАЛА
# =====================================================================

def monte_carlo_integral(f_func, a, b, n_samples, seed=42):
    """
    Классический метод Монте-Карло (метод средних значений):
    I ≈ (b - a) * (1 / N) * sum(f(x_i)), x_i ~ U(a, b).
    Возвращает оценку интеграла и стандартную статистическую ошибку (1 sigma).
    """
    rng = np.random.default_rng(seed)
    x_rand = rng.uniform(a, b, size=n_samples)
    f_vals = f_func(x_rand)
    mean_f = np.mean(f_vals)
    std_f = np.std(f_vals, ddof=1)
    estimate = (b - a) * mean_f
    std_error = (b - a) * std_f / np.sqrt(n_samples)
    return estimate, std_error


# =====================================================================
# 4. ОСНОВНЫЕ ВЫЧИСЛЕНИЯ, СОХРАНЕНИЕ ОТВЕТОВ И ГРАФИКОВ
# =====================================================================

def run_task_vii_9_5_v():
    # --- 1. Методы Ньютона-Котеса + правило Рунге (шаг h = 0.15 и разреженный шаг 2h = 0.30) ---
    x_2h = x_tab[::2]
    f_2h = f_tab[::2]

    # Прямоугольники
    I_rect_left_h = rect_left_tab(x_tab, f_tab)
    I_rect_left_2h = rect_left_tab(x_2h, f_2h)
    err_rl, ref_rl = runge_estimate(I_rect_left_h, I_rect_left_2h, p=1)

    I_rect_right_h = rect_right_tab(x_tab, f_tab)
    I_rect_right_2h = rect_right_tab(x_2h, f_2h)
    err_rr, ref_rr = runge_estimate(I_rect_right_h, I_rect_right_2h, p=1)

    I_rect_mid_h = rect_mid_tab(x_tab, f_continuous)
    I_rect_mid_2h = rect_mid_tab(x_2h, f_continuous)
    err_rm, ref_rm = runge_estimate(I_rect_mid_h, I_rect_mid_2h, p=2)

    # Трапеции (основное требование VII.9.5)
    I_trap_h = trapezoidal_tab(x_tab, f_tab)
    I_trap_2h = trapezoidal_tab(x_2h, f_2h)
    err_trap, ref_trap = runge_estimate(I_trap_h, I_trap_2h, p=2)

    # Симпсон (для сравнения с уточнённым по Рунге методом трапеций)
    I_simp_h = simpson_tab(x_tab, f_tab)
    I_simp_2h = simpson_tab(x_2h, f_2h)
    err_simp, ref_simp = runge_estimate(I_simp_h, I_simp_2h, p=4)

    with open("answer/VII_9_5_v_newton_cotes_and_runge_answer.txt", "w", encoding="utf-8") as f:
        f.write("ЗАДАЧА VII.9.5 (в): Методы Ньютона-Котеса и оценка погрешности по правилу Рунге\n")
        f.write("=" * 82 + "\n")
        f.write("Отрезок интегрирования: [0, 1.2], основной шаг h = 0.15 (N = 8), грубый шаг 2h = 0.30 (N = 4)\n\n")

        f.write("1. МЕТОД ТРАПЕЦИЙ И УТОЧНЕНИЕ ПО РУНГЕ (основное задание VII.9.5):\n")
        f.write(f"  I_trap(h = 0.15)  = {I_trap_h:.8f}\n")
        f.write(f"  I_trap(2h = 0.30) = {I_trap_2h:.8f}\n")
        f.write(f"  Оценка погрешности по Рунге (p = 2): R_h = {err_trap:.8f}\n")
        f.write(f"  Уточнённое по Рунге/Ричардсону значение: I_R = {ref_trap:.8f}\n")
        f.write(f"  Сравнение с формулой Симпсона I_simp(h):  |I_R - I_simp| = {abs(ref_trap - I_simp_h):.2e}\n\n")

        f.write("2. МЕТОД ПРЯМОУГОЛЬНИКОВ:\n")
        f.write(f"  а) Левые прямоугольники:   I(h) = {I_rect_left_h:.8f}, I(2h) = {I_rect_left_2h:.8f} | "
                f"Погрешность Рунге (p=1): {err_rl:.8f} | Уточн.: {ref_rl:.8f}\n")
        f.write(f"  б) Правые прямоугольники:  I(h) = {I_rect_right_h:.8f}, I(2h) = {I_rect_right_2h:.8f} | "
                f"Погрешность Рунге (p=1): {err_rr:.8f} | Уточн.: {ref_rr:.8f}\n")
        f.write(f"  в) Средние прямоугольники: I(h) = {I_rect_mid_h:.8f}, I(2h) = {I_rect_mid_2h:.8f} | "
                f"Погрешность Рунге (p=2): {err_rm:.8f} | Уточн.: {ref_rm:.8f}\n\n")

        f.write("3. МЕТОД СИМПСОНА:\n")
        f.write(f"  I_simp(h = 0.15)  = {I_simp_h:.8f}\n")
        f.write(f"  I_simp(2h = 0.30) = {I_simp_2h:.8f}\n")
        f.write(f"  Оценка погрешности по Рунге (p = 4): R_h = {err_simp:.8f}\n")
        f.write(f"  Уточнённое по Ричардсону значение:   I_R = {ref_simp:.8f}\n")

    # --- 2. Метод Гаусса (по 2, 3 и 4 точкам с переносом с [-1, 1] на [0, 1.2]) ---
    gauss_results = {}
    gauss_mapped_nodes = {}
    for n_pts in [2, 3, 4]:
        val, x_map = gauss_quadrature(f_continuous, a_lim, b_lim, n_pts)
        gauss_results[n_pts] = val
        gauss_mapped_nodes[n_pts] = x_map

    with open("answer/VII_9_5_v_gauss_quadrature_answer.txt", "w", encoding="utf-8") as f:
        f.write("ЗАДАЧА VII.9.5 (в): Квадратурные формулы Гаусса на [0, 1.2] (по 2, 3, 4 точкам)\n")
        f.write("=" * 82 + "\n")
        f.write("Линейное преобразование узлов с [-1, 1] на [0, 1.2]: x_i = 0.6 + 0.6 * t_i.\n")
        f.write("Для вычисления f(x_i) в нетабличных точках использовано кубическое сплайн-восполнение.\n\n")
        for n_pts in [2, 3, 4]:
            f.write(f"Формула Гаусса по {n_pts} узлам (алгебраическая точность 2n-1 = {2*n_pts - 1}):\n")
            f.write(f"  Узлы t_i на [-1, 1]:    {np.round(GAUSS_TABLE[n_pts]['nodes'], 6)}\n")
            f.write(f"  Узлы x_i на [0, 1.2]:   {np.round(gauss_mapped_nodes[n_pts], 6)}\n")
            f.write(f"  Веса c_i:               {np.round(GAUSS_TABLE[n_pts]['weights'], 6)}\n")
            f.write(f"  Значение интеграла:     I_Gauss({n_pts}) = {gauss_results[n_pts]:.8f}\n\n")

    # --- 3. Метод Монте-Карло ---
    mc_counts = [100, 1000, 10000, 100000, 1000000]
    mc_results = []
    for N in mc_counts:
        est, std_err = monte_carlo_integral(f_continuous, a_lim, b_lim, N, seed=42)
        mc_results.append((N, est, std_err))

    with open("answer/VII_9_5_v_monte_carlo_answer.txt", "w", encoding="utf-8") as f:
        f.write("ЗАДАЧА VII.9.5 (в): Расчёт интеграла методом Монте-Карло на [0, 1.2]\n")
        f.write("=" * 82 + "\n")
        f.write(f"{'Число испытаний N':>20} | {'Оценка интеграла I_MC':>22} | {'Стат. ошибка (1 sigma)':>24}\n")
        f.write("-" * 82 + "\n")
        for N, est, std_err in mc_results:
            f.write(f"{N:>20,d} | {est:>22.8f} | {std_err:>24.8f}\n")
        f.write("-" * 82 + "\n")
        f.write("Теоретическая скорость сходимости метода Монте-Карло: O(1 / sqrt(N)).\n")

    # --- 4. Сводная таблица всех методов ---
    with open("answer/VII_9_5_v_all_methods_summary.txt", "w", encoding="utf-8") as f:
        f.write("ЗАДАЧА VII.9.5 (в): Сводная таблица результатов всех методов интегрирования\n")
        f.write("=" * 82 + "\n")
        summary_rows = [
            ("Левые прямоугольники (h=0.15)", I_rect_left_h),
            ("Правые прямоугольники (h=0.15)", I_rect_right_h),
            ("Средние прямоугольники (h=0.15)", I_rect_mid_h),
            ("Метод трапеций (h=0.15) [основной]", I_trap_h),
            ("Метод трапеций (уточн. по Рунге)", ref_trap),
            ("Метод Симпсона (h=0.15)", I_simp_h),
            ("Метод Симпсона (уточн. по Рунге)", ref_simp),
            ("Квадратура Гаусса (n = 2 точки)", gauss_results[2]),
            ("Квадратура Гаусса (n = 3 точки)", gauss_results[3]),
            ("Квадратура Гаусса (n = 4 точки)", gauss_results[4]),
            ("Метод Монте-Карло (N = 1 000 000)", mc_results[-1][1]),
        ]
        for name, val in summary_rows:
            f.write(f"{name:<42} : {val:>14.8f}\n")

    # =====================================================================
    # ПОСТРОЕНИЕ АНАЛИТИЧЕСКИХ ГРАФИКОВ (В ПАПКУ ./img/)
    # =====================================================================

    # --- График 1: Геометрическая интерпретация методов Ньютона-Котеса и Гаусса ---
    fig1, axes1 = plt.subplots(1, 2, figsize=(13.5, 5.5))
    fig1.suptitle("Задача VII.9.5 (в): Визуализация квадратур Ньютона-Котеса и узлов Гаусса", fontsize=13, fontweight="bold")

    x_fine = np.linspace(a_lim, b_lim, 400)
    y_fine = f_continuous(x_fine)

    axes1[0].plot(x_fine, y_fine, color="navy", lw=2, label="Сплайн-интерполянт f(x)")
    for i in range(len(x_tab) - 1):
        xs_trap = [x_tab[i], x_tab[i], x_tab[i + 1], x_tab[i + 1]]
        ys_trap = [0, f_tab[i], f_tab[i + 1], 0]
        axes1[0].fill(xs_trap, ys_trap, color="royalblue", alpha=0.25, edgecolor="royalblue",
                      label="Элементарные трапеции" if i == 0 else "")
    axes1[0].scatter(x_tab, f_tab, color="red", zorder=5, label="Табличные узлы (h=0.15)")
    axes1[0].set_ylim(0, 2.35)
    axes1[0].set_title(f"Метод трапеций (I = {I_trap_h:.5f}, R_h = {err_trap:.5f})")
    axes1[0].set_xlabel("x")
    axes1[0].set_ylabel("f(x)")
    axes1[0].legend()

    axes1[1].plot(x_fine, y_fine, color="navy", lw=2, label="Восполненная функция f(x)")
    g_colors = {2: "darkorange", 3: "seagreen", 4: "purple"}
    g_markers = {2: "s", 3: "^", 4: "D"}
    for n_pts in [2, 3, 4]:
        gn = gauss_mapped_nodes[n_pts]
        axes1[1].scatter(gn, f_continuous(gn), color=g_colors[n_pts], marker=g_markers[n_pts], s=75, zorder=5,
                         label=f"Узлы Гаусса n={n_pts} (I = {gauss_results[n_pts]:.5f})")
    axes1[1].set_ylim(0.8, 2.35)
    axes1[1].set_title("Отображённые узлы квадратур Гаусса на [0, 1.2]")
    axes1[1].set_xlabel("x")
    axes1[1].set_ylabel("f(x)")
    axes1[1].legend()

    plt.tight_layout()
    fig1.savefig("img/VII_9_5_v_newton_cotes_and_gauss_geometry.png", dpi=200)
    show_with_shortcuts(fig1)

    # --- График 2: Сходимость метода Монте-Карло и доверительный интервал ---
    fig2, axes2 = plt.subplots(1, 2, figsize=(13.5, 5.5))
    fig2.suptitle("Задача VII.9.5 (в): Статистический анализ метода Монте-Карло", fontsize=13, fontweight="bold")

    N_grid = np.logspace(2, 6, 35, dtype=int)
    mc_ests = []
    mc_errs = []
    for N in N_grid:
        e, se = monte_carlo_integral(f_continuous, a_lim, b_lim, int(N), seed=42)
        mc_ests.append(e)
        mc_errs.append(se)
    mc_ests = np.array(mc_ests)
    mc_errs = np.array(mc_errs)

    axes2[0].semilogx(N_grid, mc_ests, color="teal", lw=1.8, label="Оценка Монте-Карло I_MC(N)")
    axes2[0].fill_between(N_grid, mc_ests - mc_errs, mc_ests + mc_errs, color="teal", alpha=0.2,
                          label="Доверительный коридор ±1σ")
    axes2[0].axhline(I_simp_h, color="crimson", linestyle="--", lw=1.5,
                     label=f"Эталон (Симпсон = {I_simp_h:.5f})")
    axes2[0].set_title("Стабилизация оценки интеграла при росте N")
    axes2[0].set_xlabel("Число случайных точек N (лог. шкала)")
    axes2[0].set_ylabel("Значение интеграла")
    axes2[0].legend()

    axes2[1].loglog(N_grid, mc_errs, "o-", color="darkorange", markersize=4, label="Статистическая ошибка σ(N)")
    axes2[1].loglog(N_grid, mc_errs[0] * np.sqrt(N_grid[0] / N_grid), "--", color="black",
                    label=r"Теоретический закон $\mathcal{O}(N^{-1/2})$")
    axes2[1].set_title("Скорость убывания погрешности Монте-Карло")
    axes2[1].set_xlabel("Число случайных точек N (лог. шкала)")
    axes2[1].set_ylabel("Стандартная ошибка (лог. шкала)")
    axes2[1].legend()

    plt.tight_layout()
    fig2.savefig("img/VII_9_5_v_monte_carlo_convergence_analysis.png", dpi=200)
    show_with_shortcuts(fig2)

    # --- График 3: Итоговое сравнение значений интеграла по всем методам ---
    fig3, ax3 = plt.subplots(figsize=(11.5, 5.5))
    labels = [
        "Левые\nпрямоуг.",
        "Правые\nпрямоуг.",
        "Средние\nпрямоуг.",
        "Трапеции\n(h=0.15)",
        "Трапеции\n(Рунге)",
        "Симпсон\n(h=0.15)",
        "Гаусс\n(n=2)",
        "Гаусс\n(n=3)",
        "Гаусс\n(n=4)",
        "Монте-Карло\n(N=10^6)"
    ]
    values = [
        I_rect_left_h, I_rect_right_h, I_rect_mid_h,
        I_trap_h, ref_trap, I_simp_h,
        gauss_results[2], gauss_results[3], gauss_results[4],
        mc_results[-1][1]
    ]
    colors = [
        "lightcoral", "salmon", "cornflowerblue",
        "royalblue", "navy", "seagreen",
        "orange", "darkorange", "purple", "teal"
    ]

    bars = ax3.bar(labels, values, color=colors, edgecolor="black", alpha=0.88)
    ax3.axhline(I_simp_h, color="red", linestyle="--", lw=1.3, label=f"Эталон (Симпсон = {I_simp_h:.5f})")
    ax3.set_ylabel("Вычисленное значение интеграла")
    ax3.set_title("Задача VII.9.5 (в): Сравнение результатов всех реализованных методов")
    ax3.set_ylim(1.25, 1.62)
    ax3.legend()

    for bar, val in zip(bars, values):
        ax3.annotate(f"{val:.4f}",
                     xy=(bar.get_x() + bar.get_width() / 2, val),
                     xytext=(0, 4), textcoords="offset points",
                     ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    fig3.savefig("img/VII_9_5_v_all_methods_values_comparison.png", dpi=200)
    show_with_shortcuts(fig3)


# =====================================================================
# 5. ГЕНЕРАЦИЯ PDF С КРАТКИМ ОБЪЯСНЕНИЕМ ВСЕХ МЕТОДОВ
# =====================================================================

def generate_theory_pdf():
    pdf = FPDF()
    pdf.add_page()

    font_paths = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:\\Windows\\Fonts\\arial.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf"
    ]
    font_loaded = False
    for path in font_paths:
        if os.path.exists(path):
            pdf.add_font("CustomFont", "", path, uni=True)
            pdf.set_font("CustomFont", size=11)
            font_loaded = True
            break

    if not font_loaded:
        pdf.set_font("Helvetica", size=11)

    def add_section(title, body):
        pdf.set_font_size(12.5)
        pdf.cell(0, 9, title, ln=True)
        pdf.set_font_size(10)
        pdf.multi_cell(0, 5.5, body)
        pdf.ln(2.5)

    pdf.set_font_size(15)
    pdf.cell(0, 11, "Краткая теория: Методы численного интегрирования (VII.9.5 в)", ln=True, align="C")
    pdf.ln(3)

    add_section(
        "1. Составные формулы Ньютона-Котеса (прямоугольников, трапеций, Симпсона)",
        "Отрезок [a, b] разбивается на N равных частей с шагом h = (b - a)/N:\n"
        "- Метод прямоугольников: на каждом шаге функция заменяется константой (значением в левом узле, "
        "правом узле или середине отрезка). Левые и правые прямоугольники имеют 1-й порядок точности O(h), "
        "средние прямоугольники — 2-й порядок O(h^2).\n"
        "- Метод трапеций: подынтегральная функция на [x_i, x_{i+1}] заменяется линейной функцией (хордой). "
        "Формула: I ≈ h * (f_0/2 + f_1 + ... + f_{N-1} + f_N/2). Порядок точности O(h^2).\n"
        "- Метод Симпсона: на каждой паре отрезков [x_{2k}, x_{2k+2}] функция приближается параболой. "
        "Формула: I ≈ (h/3) * (f_0 + 4*f_1 + 2*f_2 + ... + 4*f_{N-1} + f_N). Порядок точности O(h^4)."
    )

    add_section(
        "2. Оценка погрешности по правилу Рунге и уточнение по Ричардсону",
        "Если метод имеет порядок точности p, то при расчёте интеграла с шагом h и разреженным шагом 2h "
        "главный член погрешности оценивается по формуле: R_h ≈ |I_h - I_{2h}| / (2^p - 1). "
        "Прибавляя поправку (I_h - I_{2h})/(2^p - 1) к I_h, получаем уточнённое значение по Ричардсону. "
        "Для метода трапеций (p = 2) уточнение по Рунге алгебраически совпадает с составной формулой Симпсона."
    )

    add_section(
        "3. Квадратурные формулы Гаусса на [a, b]",
        "Узлы t_i (корни полиномов Лежандра P_n(t)) и веса c_i из таблицы на [-1, 1] переносятся на произвольный "
        "отрезок [a, b] линейной заменой x_i = (a + b)/2 + ((b - a)/2)*t_i. Формула обеспечивает наивысшую "
        "алгебраическую степень точности 2n - 1 (для n = 2, 3, 4 точек точны многочлены до 3-й, 5-й и 7-й степеней)."
    )

    add_section(
        "4. Метод Монте-Карло",
        "Вероятностный метод вычисления интеграла на основе закона больших чисел: "
        "I = int_a^b f(x) dx ≈ (b - a) * (1/N) * sum_{i=1}^N f(x_i), где x_i — независимые равномерно "
        "распределённые на [a, b] случайные числа. Скорость сходимости составляет O(1/sqrt(N)) и не зависит "
        "от размерности интеграла."
    )

    pdf.output("answer/VII_9_5_v_Methods_Explanation.pdf")


if __name__ == "__main__":
    print("Выполнение вычислений по задаче VII.9.5 (в)... (Нажмите 'q' или 'Esc' для закрытия окна графика)")
    run_task_vii_9_5_v()
    generate_theory_pdf()
    print("Готово! Ответы сохранены в папку 'answer/', графики — в папку 'img/'.")
