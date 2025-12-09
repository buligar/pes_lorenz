import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from mpl_toolkits.mplot3d import Axes3D  # необходимо для 3D-проекций

mpl.rcParams.update({
    "font.size": 20,
    "axes.labelsize": 22,
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,
    "legend.fontsize": 20,
    "figure.titlesize": 24,
})

# --- Вспомогательные функции --------------------------------------------------

def current_from_rate(r, tau_rc=0.02, tau_ref=0.002):
    # Обратная функция LIF: требуемый ток для заданной частоты r (Гц)
    k = (1.0 / r - tau_ref) / tau_rc
    return 1.0 / (1.0 - np.exp(-k))

def init_population(N, D, rng, tau_rc, tau_ref):
    # Случайные энкодеры в R^D и параметры аффинного преобразования J = gain*(enc·x) + bias
    enc = rng.normal(size=(N, D))
    enc /= np.linalg.norm(enc, axis=1, keepdims=True) + 1e-12
    x_intercepts = rng.uniform(-1.0, 1.0, size=N)
    max_rates    = rng.uniform(100.0, 200.0, size=N)
    Jmax = current_from_rate(max_rates, tau_rc, tau_ref)
    gain = (Jmax - 1.0) / (1.0 - x_intercepts)
    bias = 1.0 - gain * x_intercepts
    return enc, gain, bias

def lorenz_rk4_trajectory(T, dt, x0, sigma=10, rho=28, beta=2.667):
    t = np.arange(0.0, T + dt, dt)
    N_t = t.size
    u = np.zeros((N_t, 3))
    u[0] = np.asarray(x0, dtype=float)

    def f(s):
        x, y, z = s
        return np.array([sigma * (y - x),
                         x * rho - x * z - y,
                         x * y - beta * z], dtype=float)

    s = u[0].copy()
    for n in range(1, N_t):
        k1 = f(s)
        k2 = f(s + 0.5 * dt * k1)
        k3 = f(s + 0.5 * dt * k2)
        k4 = f(s + dt * k3)
        s = s + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        u[n] = s

    scale = np.max(np.abs(u), axis=0)
    u_norm = u / scale
    return t, u, u_norm

def concat_spikes(times_list, ids_list):
    if times_list:
        return np.concatenate(times_list), np.concatenate(ids_list)
    else:
        return np.array([]), np.array([])

# --- Параметры модели ---------------------------------------------------------

rng = np.random.default_rng(1)

# Время и шаг интегрирования
T, dt = 50.0, 0.001
t, u, u_norm = lorenz_rk4_trajectory(T, dt, x0=[1.0, 1.0, 1.0])

N_t = t.size
D = 3                       # размерность состояния (Лоренц)

tau_syn = 0.05
tau_rc  = 0.02
tau_ref = 0.002
eta = 1e-3                  # скорость обучения PES

# размеры популяций
N1 = 100
N2 = 100
N3 = 100

# --- Инициализация популяций --------------------------------------------------

enc1, gain1, bias1 = init_population(N1, D, rng, tau_rc, tau_ref)
enc2, gain2, bias2 = init_population(N2, D, rng, tau_rc, tau_ref)
enc3, gain3, bias3 = init_population(N3, D, rng, tau_rc, tau_ref)

# Декодер pop2 → R^3 (обучаемый)
W2 = np.zeros((N2, D))

# Мембранные потенциалы
V1 = np.zeros(N1)
V2 = np.zeros(N2)
V3 = np.zeros(N3)

# Фильтрованные активности для декодирования
a2 = np.zeros(N2)

# Реконструкция и ошибка
y   = np.zeros((N_t, D))
err = np.zeros((N_t, D))

# Контейнеры спайков
spike_times_1, spike_ids_1 = [], []
spike_times_2, spike_ids_2 = [], []
spike_times_3, spike_ids_3 = [], []

# --- Основной цикл ------------------------------------------------------------

for n in range(1, N_t):
    # Популяция o1 кодирует нормированный опорный вектор u[n] (Лоренц)
    J1 = gain1 * (enc1 @ u_norm[n]) + bias1
    V1 += (dt / tau_rc) * (-V1 + J1)
    spikes1 = (V1 >= 1.0)
    if np.any(spikes1):
        idx1 = np.flatnonzero(spikes1)
        spike_times_1.append(np.full(len(idx1), t[n]))
        spike_ids_1.append(idx1)
    V1[spikes1] = 0.0

    # Популяция o2 (реконструктор): кодирует текущее y[n-1], декодирует y_hat из a2
    J2 = gain2 * (enc2 @ y[n-1]) + bias2
    V2 += (dt / tau_rc) * (-V2 + J2)
    spikes2 = (V2 >= 1.0)
    if np.any(spikes2):
        idx2 = np.flatnonzero(spikes2)
        spike_times_2.append(np.full(len(idx2), t[n]))
        spike_ids_2.append(idx2)
    V2[spikes2] = 0.0

    # Синаптическая фильтрация и декодирование
    a2 += dt * (-a2 / tau_syn) + spikes2.astype(float) / tau_syn
    y_hat = a2 @ W2  # (D,)

    # Динамика "readout"-узла (инерционность, согласованная с фильтрацией)
    y[n] = y[n-1] + (dt / tau_syn) * (y_hat - y[n-1])

    # Ошибка и PES-обновление декодера
    e = u_norm[n] - y[n]
    err[n] = e
    W2 += eta * np.outer(a2, e) * dt

    # Популяция o3 кодирует текущее y[n] (для контроля и растров)
    J3 = gain3 * (enc3 @ y[n]) + bias3
    V3 += (dt / tau_rc) * (-V3 + J3)
    spikes3 = (V3 >= 1.0)
    if np.any(spikes3):
        idx3 = np.flatnonzero(spikes3)
        spike_times_3.append(np.full(len(idx3), t[n]))
        spike_ids_3.append(idx3)
    V3[spikes3] = 0.0

# --- Сбор спайков -------------------------------------------------------------

spk_t1, spk_i1 = concat_spikes(spike_times_1, spike_ids_1)
spk_t2, spk_i2 = concat_spikes(spike_times_2, spike_ids_2)
spk_t3, spk_i3 = concat_spikes(spike_times_3, spike_ids_3)

# --- Визуализация -------------------------------------------------------------

fig = plt.figure(figsize=(24, 16))
gs = fig.add_gridspec(2, 3, hspace=0.4, wspace=0.35)

# (a) 3D фазовый портрет опорной траектории (Лоренц, нормированный)
ax1 = fig.add_subplot(gs[0, 0], projection='3d')
ax1.plot(u_norm[:, 0], u_norm[:, 1], u_norm[:, 2], linewidth=1.2)
ax1.set_xlabel("x"); ax1.set_ylabel("y"); ax1.set_zlabel("z")
ax1.set_title("Фазовый портрет (3D)")
try:
    ax1.set_box_aspect((1, 1, 0.7))
except Exception:
    pass
ax1.grid(True)

# (b) Компоненты ошибки e = u - y
ax3 = fig.add_subplot(gs[0, 1])
ax3.plot(t, err[:, 0], linewidth=1.5, label="$e_x$")
ax3.plot(t, err[:, 1], linewidth=1.5, label="$e_y$")
ax3.plot(t, err[:, 2], linewidth=1.5, label="$e_z$")
ax3.set_xlabel("t, с")
ax3.set_title("Компоненты ошибки PES")
ax3.legend(frameon=False)
ax3.grid(True, linestyle="--", alpha=0.35)

# (c) 3D фазовый портрет реконструкции y(t)
ax2 = fig.add_subplot(gs[0, 2], projection='3d')
ax2.plot(y[:, 0], y[:, 1], y[:, 2], linewidth=1.2)
ax2.set_xlabel("x"); ax2.set_ylabel("y"); ax2.set_zlabel("z")
ax2.set_title("Фазовый портрет (3D):\n реконструкция")
try:
    ax2.set_box_aspect((1, 1, 0.7))
except Exception:
    pass
ax2.grid(True)

# (d) растр популяции o1 (кодирует u)
ax4 = fig.add_subplot(gs[1, 0])
if spk_t1.size > 0:
    ax4.plot(spk_t1, spk_i1, '|')
ax4.set_xlabel("Время, с"); ax4.set_ylabel("Нейроны $o_1$")
ax4.set_title("Спайковая активность $o_1$")
ax4.set_ylim(0, N1)
ax4.grid(True, linestyle="--", alpha=0.35)

# (e) растр популяции o2 (декодер y)
ax5 = fig.add_subplot(gs[1, 1])
if spk_t2.size > 0:
    ax5.plot(spk_t2, spk_i2, '|')
ax5.set_xlabel("Время, с"); ax5.set_ylabel("Нейроны $e$")
ax5.set_title("Спайковая активность $e$")
ax5.set_ylim(0, N2)
ax5.grid(True, linestyle="--", alpha=0.35)

# (f) растр популяции o3 (кодирует y)
ax6 = fig.add_subplot(gs[1, 2])
if spk_t3.size > 0:
    ax6.plot(spk_t3, spk_i3, '|')
ax6.set_xlabel("Время, с"); ax6.set_ylabel("Нейроны $o_2$")
ax6.set_title("Спайковая активность $o_2$")
ax6.set_ylim(0, N3)
ax6.grid(True, linestyle="--", alpha=0.35)

plt.savefig("overview_pes_lorenz.png", dpi=200, bbox_inches="tight")
plt.show()
